# Anime Live Wallpaper 4K

Turn any static anime illustration into a **razor-sharp 4K seamless-looping live wallpaper MP4** in one command — combining pure PyTorch **RealESRGAN 4× anime super-resolution** (`RealESRGAN_x4plus_anime_6B`, zero `basicsr` dependency) with **GPU bicubic animation** and **FFmpeg H.264** encoding.

将任意二次元静态插画一键转换为 **真 4K 无缝循环动态壁纸 MP4** —— 纯 PyTorch 动漫 4× AI 超分（零 `basicsr` 依赖，首次运行自动下载权重）+ CUDA 双三次高锐度动效渲染 + FFmpeg 高码率输出，可直接导入 Wallpaper Engine 或 Antigravity 主题引擎。

---

## Features / 核心特性

- **Zero-Bloat 4× Anime Super-Resolution**：内置纯 PyTorch `RRDBNet` 推理，直接加载官方 `RealESRGAN_x4plus_anime_6B` 权重（约 17 MB，首次运行自动下载并本地缓存），在 CUDA 显卡上开启 FP16 分块超分 + 超采样抗锯齿，几秒内消除 JPEG 噪点并锐化发丝与眼部细节。
- **GPU Bicubic Seamless Animation**：全流程 `torch.nn.functional.grid_sample(..., mode="bicubic")` 显卡加速（RTX 4060 渲染 12 秒 4K 仅需 ~30 秒），所有镜头呼吸、2.5D 边缘视差、微风飘动、体积光束与粒子生命周期严格按整数周期闭合，**首尾 100% 无缝循环**。
- **Face-Lock Protection（脸部零畸变保护）**：可自定义保护椭圆 `--face-box`，自动锁定人物脸部与五官区域，屏蔽微风形变与泛光雾化，确保人物清晰如原画。
- **4 Curated Atmosphere Presets（4 套氛围预设）**：
  - `lily`：斜向丁达尔光柱 + 飘浮半透明白百合花瓣 + 丁香/珠光香尘
  - `wind`：清冷流风微尘 + 青金羽翼飘落 + 柔和风流光泽
  - `tech`：赛博粉青数位雪绒像素 + 科技光晕微闪
  - `calm`：极简呼吸镜头 + 克制微尘光斑（最适合放在代码/聊天文字后方）

---

## Requirements / 环境要求

- Python **3.10+**
- **FFmpeg** on `PATH`
- PyTorch（推荐安装 CUDA 版本以启用显卡加速）

## Installation / 安装

```bash
git clone https://github.com/Stracb/anime-live-wallpaper-4k.git
cd anime-live-wallpaper-4k
pip install -r requirements.txt
# Optional: install as a CLI command / 可选：安装为命令行工具
pip install -e .
```

## Quick Start / 快速上手

```bash
# List all built-in atmosphere presets / 查看所有内置氛围预设
python -m anime_live_wallpaper --list-presets

# Default: 4x anime super-resolution + 4K (3840px wide) seamless 12s MP4
python -m anime_live_wallpaper input.jpg -o output/live-4k.mp4 --preset lily

# Also save the 4K super-resolved static PNG alongside the video
python -m anime_live_wallpaper input.jpg -o output/live-4k.mp4 --preset wind --save-sr output/upscaled-4k.png

# Faster 1080p render without super-resolution
python -m anime_live_wallpaper input.jpg --preset calm --width 1920 --no-sr
```

### CLI Options / 常用参数

| Flag | Default | Description |
| --- | --- | --- |
| `--preset` | `lily` | `lily` / `wind` / `tech` / `calm` |
| `--list-presets` | `False` | 列出所有内置氛围预设说明并退出 |
| `--width` | `3840` | 输出视频宽度（自动按原图比例对齐 16 的倍数） |
| `--fps` | `30` | 帧率 |
| `--duration` | `12` | 循环时长（秒） |
| `--crf` | `14` | H.264 压缩质量（越小越清晰） |
| `--no-sr` | `False` | 跳过 RealESRGAN 4× 超分 |
| `--save-sr` | `None` | 同时导出 4K 超分静态 PNG |
| `--face-box` | `0.50,0.30,0.11,0.20` | 脸部零形变保护区 `cx,cy,rx,ry`（归一化 `0..1`） |
| `--model-dir` | `models` | 模型权重缓存目录 |
| `--device` | auto | `cuda` 或 `cpu` |

---

## Credits & License / 致谢与许可

- Super-resolution architecture & pretrained weights: [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (`RealESRGAN_x4plus_anime_6B`, BSD-3-Clause).
- Licensed under the [MIT License](./LICENSE).
