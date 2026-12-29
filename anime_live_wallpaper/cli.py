"""Command-line entry point for anime-live-wallpaper-4k."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence, Tuple

import cv2

from . import __version__
from .animator import render_live_wallpaper
from .presets import PRESETS
from .upscaler import ensure_model_weights, upscale_anime_bgr


def _parse_face_box(raw: str) -> Tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Expected 4 comma-separated floats: cx,cy,rx,ry (normalized 0..1)")
    return (parts[0], parts[1], parts[2], parts[3])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="anime-live-wallpaper",
        description="Turn any static anime illustration into a razor-sharp 4K seamless-looping live wallpaper MP4.",
    )
    p.add_argument("input", nargs="?", type=Path, default=None, help="Path to source anime image (JPG / PNG / WebP).")
    p.add_argument("--list-presets", action="store_true", help="List available atmosphere presets and exit.")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output MP4 path (default: <input>-live.mp4).")
    p.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="lily",
        help="Atmosphere preset: lily (petals+beam), wind (feathers+breeze), tech (digital snow), calm (minimal).",
    )
    p.add_argument("--width", type=int, default=3840, help="Target video width in pixels (default: 3840 for 4K).")
    p.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30).")
    p.add_argument("--duration", type=int, default=12, help="Loop duration in seconds (default: 12).")
    p.add_argument("--crf", type=int, default=14, help="H.264 CRF quality (lower = sharper, default: 14).")
    p.add_argument("--no-sr", action="store_true", help="Skip 4x RealESRGAN anime super-resolution.")
    p.add_argument("--save-sr", type=Path, default=None, help="Optional path to also save the 4K super-resolved PNG.")
    p.add_argument("--model-dir", type=Path, default=Path("models"), help="Directory to cache RealESRGAN weights.")
    p.add_argument(
        "--face-box",
        type=_parse_face_box,
        default=(0.50, 0.30, 0.11, 0.20),
        help="Protected face ellipse cx,cy,rx,ry in [0..1] (default: 0.50,0.30,0.11,0.20).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for particles and motes.")
    p.add_argument("--device", choices=("cuda", "cpu"), default=None, help="Compute device (default: auto CUDA).")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_presets:
        print("Available atmosphere presets:")
        for key in sorted(PRESETS.keys()):
            preset = PRESETS[key]
            print(f"  - {preset.name:<6} : {preset.description}")
        return 0

    if args.input is None:
        parser.error("the following arguments are required: input")
    if not args.input.is_file():
        print(f"Error: input image not found: {args.input}", file=sys.stderr)
        return 1

    img_bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"Error: failed to decode image: {args.input}", file=sys.stderr)
        return 1

    if not args.no_sr:
        model_path = ensure_model_weights(args.model_dir)
        sr_target_w = max(4096, int(round(args.width * 1.07)))
        img_bgr = upscale_anime_bgr(img_bgr, model_path=model_path, target_width=sr_target_w, device_str=args.device)
        if args.save_sr is not None:
            args.save_sr.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_sr), img_bgr)
            print(f"[SR] Saved super-resolved static image to {args.save_sr}")

    out_path = args.output or args.input.with_name(f"{args.input.stem}-{args.preset}-live.mp4")
    render_live_wallpaper(
        src_bgr=img_bgr,
        out_path=out_path,
        preset=PRESETS[args.preset],
        target_width=args.width,
        fps=args.fps,
        duration_sec=args.duration,
        crf=args.crf,
        face_box=args.face_box,
        seed=args.seed,
        device_str=args.device,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[Done] {out_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
