"""Pure PyTorch RealESRGAN_x4plus_anime_6B 4x anime super-resolution (no basicsr dependency)."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_FILENAME = "RealESRGAN_x4plus_anime_6B.pth"
MODEL_URLS = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "https://huggingface.co/lllyasviel/Annotators/resolve/main/RealESRGAN_x4plus_anime_6B.pth",
    "https://hf-mirror.com/lllyasviel/Annotators/resolve/main/RealESRGAN_x4plus_anime_6B.pth",
)


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """RealESRGAN_x4plus_anime_6B generator network."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 6,
        num_grow_ch: int = 32,
    ):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def ensure_model_weights(model_dir: Path) -> Path:
    """Return local path to RealESRGAN_x4plus_anime_6B.pth, downloading if needed."""
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / MODEL_FILENAME
    if target.is_file() and target.stat().st_size > 10_000_000:
        return target

    tmp = target.with_suffix(".pth.part")
    last_err: Optional[Exception] = None
    for url in MODEL_URLS:
        try:
            print(f"[SR] Downloading {MODEL_FILENAME} from {url} ...")
            resp = requests.get(url, timeout=45, stream=True)
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            if tmp.stat().st_size > 10_000_000:
                os.replace(tmp, target)
                print(f"[SR] Saved weights to {target}")
                return target
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            print(f"[SR] Mirror failed ({exc}), trying next ...")

    raise RuntimeError(f"Failed to download {MODEL_FILENAME} from all mirrors: {last_err}")


def upscale_anime_bgr(
    img_bgr: np.ndarray,
    model_path: Path,
    target_width: Optional[int] = 4096,
    tile_size: int = 512,
    tile_pad: int = 32,
    device_str: Optional[str] = None,
) -> np.ndarray:
    """Run tiled 4x anime super-resolution (FP16 on CUDA) and optional Lanczos/Area downsample."""
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_fp16 = device.type == "cuda"

    model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=6, num_grow_ch=32)
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=True)
    state = ckpt.get("params_ema") or ckpt.get("params") or ckpt
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    if use_fp16:
        model.half()

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t_in = torch.from_numpy(np.transpose(img_rgb, (2, 0, 1))).unsqueeze(0)

    _, _, h, w = t_in.shape
    scale = 4
    output = torch.zeros((1, 3, h * scale, w * scale), dtype=torch.float32)

    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)
    print(f"[SR] Upscaling {w}x{h} -> {w * scale}x{h * scale} on {device} ({tiles_x}x{tiles_y} tiles) ...")

    with torch.no_grad():
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                ofs_x = tx * tile_size
                ofs_y = ty * tile_size
                in_x0 = max(ofs_x - tile_pad, 0)
                in_x1 = min(ofs_x + tile_size + tile_pad, w)
                in_y0 = max(ofs_y - tile_pad, 0)
                in_y1 = min(ofs_y + tile_size + tile_pad, h)

                tile = t_in[:, :, in_y0:in_y1, in_x0:in_x1].to(device)
                if use_fp16:
                    tile = tile.half()
                pred = model(tile).float().clamp(0.0, 1.0).cpu()

                out_x0 = ofs_x * scale
                out_x1 = min((tx + 1) * tile_size, w) * scale
                out_y0 = ofs_y * scale
                out_y1 = min((ty + 1) * tile_size, h) * scale

                crop_x0 = (ofs_x - in_x0) * scale
                crop_x1 = crop_x0 + (out_x1 - out_x0)
                crop_y0 = (ofs_y - in_y0) * scale
                crop_y1 = crop_y0 + (out_y1 - out_y0)

                output[:, :, out_y0:out_y1, out_x0:out_x1] = pred[:, :, crop_y0:crop_y1, crop_x0:crop_x1]

    out_rgb = (output.squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    if target_width and target_width < out_bgr.shape[1]:
        target_h = int(round(out_bgr.shape[0] * (target_width / out_bgr.shape[1])))
        target_h -= target_h % 2
        out_bgr = cv2.resize(out_bgr, (target_width, target_h), interpolation=cv2.INTER_AREA)

    return out_bgr
