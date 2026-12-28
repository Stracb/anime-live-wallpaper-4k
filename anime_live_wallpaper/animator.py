"""GPU-accelerated bicubic seamless-loop anime live wallpaper renderer."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .presets import AtmospherePreset


def _smoothstep_np(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_t(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _make_petal_sprite(size: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[-1.0:1.0:complex(0, size), -1.0:1.0:complex(0, size)]
    u, v = xx * 1.45, yy * 1.08
    width = 0.44 * np.cos(np.clip(v, -1.0, 1.0) * math.pi * 0.5) ** 0.72
    curve = 0.08 * np.sin(v * math.pi)
    dist = np.abs(u - curve) / (width + 1e-4)
    alpha = _smoothstep_np(1.05, 0.58, dist) * _smoothstep_np(1.0, 0.85, np.abs(v))
    vein = 0.88 + 0.12 * np.exp(-((u - curve) / 0.14) ** 2)
    tip = _smoothstep_np(-0.9, 0.9, v)
    r = np.clip(242 + 12 * vein - 10 * tip, 0, 255)
    g = np.clip(236 + 14 * vein - 16 * tip, 0, 255)
    b = np.clip(252 + 3 * vein, 0, 255)
    return np.stack([b, g, r, np.clip(alpha * 255.0, 0, 255)], axis=-1).astype(np.uint8)


def _make_feather_sprite(size: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[-1.0:1.0:complex(0, size), -1.0:1.0:complex(0, size)]
    u, v = xx * 2.1, yy * 1.05
    width = 0.42 * np.sin(np.clip((v + 1.0) * 0.5, 0.0, 1.0) * math.pi) ** 0.65
    curve = 0.10 * np.sin(v * math.pi * 0.9)
    dist = np.abs(u - curve) / (width + 1e-4)
    alpha = _smoothstep_np(1.05, 0.52, dist) * _smoothstep_np(1.0, 0.88, np.abs(v))
    shaft = np.exp(-((u - curve) / 0.06) ** 2)
    edge = _smoothstep_np(0.55, 0.95, dist) * alpha
    r = np.clip(115 + 110 * shaft + 95 * edge, 0, 255)
    g = np.clip(175 + 65 * shaft + 45 * edge, 0, 255)
    b = np.clip(225 + 25 * shaft - 30 * edge, 0, 255)
    return np.stack([b, g, r, np.clip(alpha * 255.0, 0, 255)], axis=-1).astype(np.uint8)


def _make_pixel_sprite(size: int = 48) -> np.ndarray:
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    m = size // 6
    rgba[m:size - m, m:size - m, :3] = np.array([242, 210, 255], dtype=np.uint8)
    rgba[m:size - m, m:size - m, 3] = 225
    return cv2.GaussianBlur(rgba, (5, 5), 0)


def _rotate_scale_rgba(sprite: np.ndarray, angle_deg: float, sx: float, sy: float, blur_k: int = 0) -> np.ndarray:
    h, w = sprite.shape[:2]
    nw = max(4, int(round(w * sx)))
    nh = max(4, int(round(h * sy)))
    resized = cv2.resize(sprite, (nw, nh), interpolation=cv2.INTER_AREA)
    pad = int(math.hypot(nw, nh)) + 10
    canvas = np.zeros((pad, pad, 4), dtype=np.uint8)
    ox, oy = (pad - nw) // 2, (pad - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    M = cv2.getRotationMatrix2D((pad / 2.0, pad / 2.0), angle_deg, 1.0)
    rot = cv2.warpAffine(canvas, M, (pad, pad), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if blur_k >= 3:
        blur_k += (blur_k + 1) % 2
        rot = cv2.GaussianBlur(rot, (blur_k, blur_k), 0)
    return rot


def _blend_rgba_u8(dst_u8: np.ndarray, sprite_rgba: np.ndarray, cx: float, cy: float, opacity: float) -> None:
    sh, sw = sprite_rgba.shape[:2]
    x0 = int(round(cx - sw / 2.0))
    y0 = int(round(cy - sh / 2.0))
    x1, y1 = x0 + sw, y0 + sh
    dh, dw = dst_u8.shape[:2]
    if x1 <= 0 or y1 <= 0 or x0 >= dw or y0 >= dh:
        return
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw, ch = min(x1, dw) - dx0, min(y1, dh) - dy0
    if cw <= 0 or ch <= 0:
        return
    crop = sprite_rgba[sy0:sy0 + ch, sx0:sx0 + cw]
    a = (crop[:, :, 3:4].astype(np.float32) / 255.0) * opacity
    rgb = crop[:, :, :3].astype(np.float32)
    region = dst_u8[dy0:dy0 + ch, dx0:dx0 + cw].astype(np.float32)
    dst_u8[dy0:dy0 + ch, dx0:dx0 + cw] = np.clip(region * (1.0 - a * 0.70) + rgb * (a * 0.90), 0, 255).astype(np.uint8)


def _compute_output_dims(src_w: int, src_h: int, target_width: int) -> Tuple[int, int]:
    w = max(256, target_width - (target_width % 16))
    h = int(round(src_h * (w / src_w)))
    h = max(256, h - (h % 16))
    return w, h


def render_live_wallpaper(
    src_bgr: np.ndarray,
    out_path: Path,
    preset: AtmospherePreset,
    target_width: int = 3840,
    fps: int = 30,
    duration_sec: int = 12,
    crf: int = 14,
    face_box: Tuple[float, float, float, float] = (0.50, 0.30, 0.11, 0.20),
    seed: int = 42,
    device_str: Optional[str] = None,
) -> Path:
    """Render a seamless-looping H.264 live wallpaper video from a BGR image."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg not found on PATH. Please install FFmpeg first.")

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    W, H = _compute_output_dims(src_bgr.shape[1], src_bgr.shape[0], target_width)
    n_frames = fps * duration_sec

    # Guarantee at least 5% overscan so breathing zoom & parallax never upscale pixels
    min_ow = int(round(W * 1.055))
    min_oh = int(round(H * 1.055))
    if src_bgr.shape[1] < min_ow or src_bgr.shape[0] < min_oh:
        scale_up = max(min_ow / src_bgr.shape[1], min_oh / src_bgr.shape[0])
        base_bgr = cv2.resize(
            src_bgr,
            (int(round(src_bgr.shape[1] * scale_up)), int(round(src_bgr.shape[0] * scale_up))),
            interpolation=cv2.INTER_LANCZOS4,
        )
    else:
        base_bgr = src_bgr

    OW, OH = base_bgr.shape[1], base_bgr.shape[0]
    ox_base = (OW - W) / 2.0
    oy_base = (OH - H) / 2.0
    scale_px = W / 3840.0

    print(f"[Render] {W}x{H} @ {fps}fps ({duration_sec}s, {n_frames} frames) | preset={preset.name} | device={device}")

    base_t = torch.from_numpy(base_bgr.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
    gx_1d = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32)
    gy_1d = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(gy_1d, gx_1d, indexing="ij")
    px, py = gx * W, gy * H

    # 1. Face & upper-subject protection mask (zero warp & zero bloom washout over face)
    fcx, fcy, frx, fry = face_box
    face_dist = torch.sqrt(((gx - fcx) / max(0.02, frx)) ** 2 + ((gy - fcy) / max(0.02, fry)) ** 2)
    face_protect = _smoothstep_t(0.68, 1.28, face_dist)

    # 2. Gentle breeze mask for hair tips, sleeves & lower drapery
    left_flow = torch.exp(-(((gx - (fcx - 0.09)) / 0.085) ** 2 + ((gy - (fcy + 0.28)) / 0.21) ** 2))
    right_flow = torch.exp(-(((gx - (fcx + 0.09)) / 0.095) ** 2 + ((gy - (fcy + 0.31)) / 0.23) ** 2))
    lower_flow = torch.exp(-(((gx - fcx) / 0.16) ** 2 + ((gy - min(0.92, fcy + 0.55)) / 0.20) ** 2))
    wind_mask = torch.clamp(left_flow + right_flow + lower_flow * 1.2, 0.0, 1.0) * face_protect
    flutter_scale = (4.8 + 6.2 * _smoothstep_t(0.55, 0.95, gy)) * scale_px * preset.wind_strength

    # 3. 2.5D edge depth parallax
    fg_parallax = torch.clamp(_smoothstep_t(0.34, 0.12, gx) + _smoothstep_t(0.68, 0.88, gx), 0.0, 1.0)

    # 4. Optional diagonal volumetric light shaft
    beam_perp = (gx - 0.60) * 0.54 + (gy - 0.44) * 0.84
    beam_along = (gx - 0.54) * 0.84 - (gy - 0.44) * 0.54
    beam_weight = (
        _smoothstep_t(-0.55, 0.20, beam_along)
        * _smoothstep_t(0.68, 0.15, beam_along)
        * _smoothstep_t(0.22, 0.38, gx)
        * (0.35 + 0.65 * face_protect)
    )

    # 5. Subtle background shimmer mask
    bg_shimmer_mask = _smoothstep_t(0.86, 0.52, gy) * _smoothstep_t(0.18, 0.34, gx) * _smoothstep_t(0.86, 0.70, gx) * face_protect

    # 6. Pre-compute soft non-face highlight bloom
    crop_c = base_bgr[int(oy_base):int(oy_base) + H, int(ox_base):int(ox_base) + W]
    small_c = cv2.resize(crop_c, (max(64, W // 4), max(64, H // 4)), interpolation=cv2.INTER_AREA)
    gray_s = cv2.cvtColor(small_c, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hi_s = np.clip((gray_s - 0.68) / 0.32, 0.0, 1.0) ** 1.8
    bloom_s = cv2.GaussianBlur(small_c.astype(np.float32) * hi_s[:, :, None], (0, 0), sigmaX=12, sigmaY=12)
    bloom_up = cv2.resize(bloom_s, (W, H), interpolation=cv2.INTER_LINEAR)
    bloom_t = torch.from_numpy(bloom_up.transpose(2, 0, 1)).to(device) * face_protect.unsqueeze(0)

    shimmer_tint = torch.tensor(preset.shimmer_tint_bgr, device=device, dtype=torch.float32).view(3, 1, 1)
    shaft_tint = torch.tensor(preset.beam_tint_bgr, device=device, dtype=torch.float32).view(3, 1, 1)

    # 7. Seamless periodic luminous motes
    rng = np.random.default_rng(seed)
    palette = [np.array(c, dtype=np.float32) for c in preset.mote_palette_bgr]
    motes = []
    for i in range(preset.mote_count):
        if preset.beam_enabled and i < int(preset.mote_count * 0.62):
            t_along = rng.uniform(-0.34, 0.48)
            t_perp = rng.normal(0.0, 0.15)
            x0 = 0.56 + t_along * 0.84 + t_perp * 0.54
            y0 = 0.45 - t_along * 0.54 + t_perp * 0.84
        else:
            x0 = rng.uniform(0.12, 0.90)
            y0 = rng.uniform(0.06, 0.92)
        vx = rng.choice([-1, 1]) * rng.uniform(0.014, 0.052)
        vy = -rng.uniform(0.04, 0.12)
        lp = rng.uniform(0.0, 1.0)
        rad = (rng.uniform(3.5, 10.5) if i % 6 != 0 else rng.uniform(13.0, 22.0)) * scale_px
        alpha = rng.uniform(0.28, 0.64) if rad < 11.5 * scale_px else rng.uniform(0.11, 0.22)
        tfreq = int(rng.choice([1, 2, 3]))
        tph = rng.uniform(0.0, 2 * math.pi)
        samp = rng.uniform(14.0, 44.0) * scale_px
        sfreq = int(rng.choice([1, 2]))
        col = palette[int(rng.integers(0, len(palette)))]
        motes.append((x0, y0, vx, vy, lp, rad, alpha, tfreq, tph, samp, sfreq, col))

    glow_cache = {}

    def get_glow(rad_i: int) -> np.ndarray:
        if rad_i not in glow_cache:
            sz = rad_i * 4 + 3
            yy, xx = np.mgrid[-sz // 2 + 1:sz // 2 + 1, -sz // 2 + 1:sz // 2 + 1].astype(np.float32)
            r2 = (xx * xx + yy * yy) / (rad_i * rad_i + 1e-5)
            glow_cache[rad_i] = 0.72 * np.exp(-r2 * 1.45) + 0.28 * np.exp(-r2 * 0.30)
        return glow_cache[rad_i]

    # 8. Foreground/midground drifting particles (petals, feathers, or digital pixels)
    sprite = None
    if preset.particle_kind == "petal":
        sprite = _make_petal_sprite(128)
    elif preset.particle_kind == "feather":
        sprite = _make_feather_sprite(128)
    elif preset.particle_kind == "pixel":
        sprite = _make_pixel_sprite(48)

    particles = []
    if sprite is not None and preset.particle_count > 0:
        for i in range(preset.particle_count):
            is_fg = i >= max(1, int(preset.particle_count * 0.72))
            sx = rng.uniform(0.12, 1.08)
            sy = rng.uniform(-0.15, 0.95)
            dxc = -rng.uniform(0.24, 0.40)
            dyc = rng.uniform(0.20, 0.36) if preset.particle_kind != "pixel" else -rng.uniform(0.18, 0.34)
            ph = rng.uniform(0.0, 1.0)
            sc = (rng.uniform(0.68, 1.08) if is_fg else rng.uniform(0.28, 0.48)) * scale_px
            bk = max(3, int(round((15 if is_fg else 3) * scale_px)))
            op = rng.uniform(0.20, 0.34) if is_fg else rng.uniform(0.34, 0.54)
            rot0 = rng.uniform(0, 360) if preset.particle_kind != "pixel" else 0.0
            rspd = (rng.choice([-1, 1]) * rng.uniform(32, 82)) if preset.particle_kind != "pixel" else 0.0
            wamp = rng.uniform(24, 58) * scale_px
            particles.append((sx, sy, dxc, dyc, ph, sc, bk, op, rot0, rspd, wamp))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        str(out_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    cx_out, cy_out = W * 0.5, H * 0.5
    rel_x, rel_y = px - cx_out, py - cy_out
    inv_ow, inv_oh = 2.0 / (OW - 1.0), 2.0 / (OH - 1.0)
    warp_mode = "bicubic" if device.type == "cuda" else "bilinear"

    with torch.no_grad():
        for f in range(n_frames):
            u = f / float(n_frames)
            theta = 2.0 * math.pi * u

            zoom = (1.0 + preset.zoom_amp) - preset.zoom_amp * math.cos(theta)
            cam_dx = 10.5 * scale_px * math.sin(theta)
            cam_dy = 5.5 * scale_px * math.sin(theta + math.pi * 0.35)

            map_x = (rel_x / zoom) + cx_out + ox_base + cam_dx - (20.0 * scale_px * math.sin(theta)) * fg_parallax
            map_y = (rel_y / zoom) + cy_out + oy_base + cam_dy - (4.5 * scale_px * math.cos(theta)) * fg_parallax

            wave1 = torch.sin(theta * 2.0 - gy * 11.0 + gx * 5.0)
            wave2 = torch.cos(theta * 1.0 - gy * 6.5 - gx * 4.0)
            map_x = map_x + wind_mask * (wave1 * 0.65 + wave2 * 0.35) * flutter_scale
            map_y = map_y + wind_mask * (wave2 * 0.45) * (flutter_scale * 0.45)

            grid = torch.stack([map_x * inv_ow - 1.0, map_y * inv_oh - 1.0], dim=-1).unsqueeze(0)
            warped = F.grid_sample(base_t, grid, mode=warp_mode, padding_mode="reflection", align_corners=True).squeeze(0)

            shimmer_band = torch.exp(-((gx - (0.52 + 0.24 * math.sin(theta))) / 0.12) ** 2)
            shimmer_val = (shimmer_band * bg_shimmer_mask * (0.5 + 0.5 * math.sin(theta + 0.7))).unsqueeze(0)
            warped = warped + shimmer_val * shimmer_tint

            if preset.beam_enabled:
                ray1 = torch.exp(-((beam_perp - 0.03 * math.sin(theta)) / 0.14) ** 2) * (0.55 + 0.45 * math.sin(theta))
                ray2 = torch.exp(-((beam_perp - 0.09 - 0.025 * math.cos(theta)) / 0.065) ** 2) * (0.5 + 0.5 * math.sin(theta * 2.0 + 1.1))
                ray3 = torch.exp(-((beam_perp + 0.08 + 0.025 * math.sin(theta)) / 0.075) ** 2) * (0.5 + 0.5 * math.cos(theta + 0.6))
                shaft = ((ray1 * 0.55 + ray2 * 0.42 + ray3 * 0.35) * beam_weight).unsqueeze(0)
                warped = warped + shaft * shaft_tint

            bloom_strength = preset.bloom_base + preset.bloom_amp * (0.5 - 0.5 * math.cos(theta))
            warped = warped + bloom_t * bloom_strength

            frame_u8 = warped.clamp(0.0, 255.0).byte().permute(1, 2, 0).contiguous().cpu().numpy()

            for (x0, y0, vx, vy, lp, rad, alpha, tfreq, tph, samp, sfreq, col) in motes:
                age = (u + lp) % 1.0
                fade = math.sin(math.pi * age) ** 1.15
                twinkle = 0.62 + 0.38 * math.sin(2.0 * math.pi * tfreq * u + tph)
                op = alpha * fade * twinkle
                if op < 0.02:
                    continue
                mx = (x0 + vx * age) * W + samp * math.sin(2.0 * math.pi * sfreq * u + tph)
                my = (y0 + vy * age) * H
                glow = get_glow(max(2, int(round(rad))))
                gh, gw = glow.shape
                ix, iy = int(round(mx)) - gw // 2, int(round(my)) - gh // 2
                xs, ys = max(0, ix), max(0, iy)
                xe, ye = min(W, ix + gw), min(H, iy + gh)
                if xe <= xs or ye <= ys:
                    continue
                gc = glow[ys - iy:ye - iy, xs - ix:xe - ix]
                roi = frame_u8[ys:ye, xs:xe].astype(np.float32)
                roi += (gc * op)[:, :, None] * col
                frame_u8[ys:ye, xs:xe] = np.clip(roi, 0, 255).astype(np.uint8)

            if sprite is not None:
                for (sx, sy, dxc, dyc, ph, sc, bk, op_base, rot0, rspd, wamp) in particles:
                    age = (u + ph) % 1.0
                    op = op_base * (math.sin(math.pi * age) ** 0.85)
                    if op < 0.02:
                        continue
                    cx_p = (sx + dxc * age) * W + wamp * math.sin(2.0 * math.pi * age + rot0)
                    cy_p = (sy + dyc * age) * H + (wamp * 0.35) * math.cos(2.0 * math.pi * age + rot0)
                    tumble = 1.0 if preset.particle_kind == "pixel" else (0.55 + 0.45 * abs(math.cos(math.pi * age * 2.0 + rot0 * 0.02)))
                    spr = _rotate_scale_rgba(sprite, rot0 + rspd * age, sc, sc * tumble, blur_k=bk)
                    _blend_rgba_u8(frame_u8, spr, cx_p, cy_p, op)

            proc.stdin.write(frame_u8.tobytes())

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with code {ret}:\n{stderr_out[-1200:]}")
    return out_path
