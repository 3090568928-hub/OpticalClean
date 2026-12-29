# 光学去摩尔纹与去紫边引擎（OpticalClean）

> 基于 Pillow 与 NumPy 的离线 2D FFT 自适应去摩尔纹、边缘去色散与抗振铃放大工具。

[![CI](https://github.com/3090568928-hub/OpticalClean/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/OpticalClean/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-475569)](LICENSE)

## 核心能力

- **冻结亮度去摩尔纹（`remove_moire`）**：在 D65 CIE Lab 空间严格锁死 `L*` 亮度通道，仅对色度 `a*`/`b*` 执行 Moisan (2011) 周期平滑分解与 2D FFT 双尺度环形 CFAR 高斯陷波；合成基准尖峰能量降幅 `-96.6%`，高频亮度相关性 `luma_hf_corr >= 0.99`。
- **窄带边缘去紫/绿边（`remove_fringing`）**：仅作用于高对比亮度边界 `1–5 px` 窄带并与邻域非边缘基线对比；基准色散降幅 `-77.6%`，非边缘纯紫/纯绿主体改动率 `0.00%`。
- **抗光晕非振铃放大（`upscale_clean`）**：Lanczos-3 重采样叠加双线性 3×3 凸包络钳位与限幅亮度微锐化，抑制高对比阶跃边缘白边过冲。
- **300% 滑块交互对比报告**：导出 `--sheet` 拼图与自包含深蓝灰 HTML 报告，包含前后滑块、8× 差异热力图、修复前后 2D FFT 频谱与陷波/色散掩码。

## 快速开始

仅依赖 `Pillow` 与 `NumPy`，无需 OpenCV 或大模型：

```bash
pip install -r requirements.txt

# 生成含彩虹摩尔纹、紫/绿边及紫色对照块的合成测试图
python -B optical_clean.py make-stress --out ./out/stress.png --width 640 --height 640

# 去摩尔纹 + 去紫/绿边，并导出 300% 拼图与离线交互报告
python -B optical_clean.py clean --in ./out/stress.png --out-dir ./out/cleaned \
  --moire 0.7 --defringe 0.7 --sheet --html ./out/report.html --json

# 批量处理目录并执行 2 倍抗振铃放大
python -B optical_clean.py clean --in ./photos --out-dir ./photos_clean \
  --upscale 2.0 --json-out ./out/batch.json
```

## 设计原则与安全边界

- **防解压炸弹与放大 DoS**：硬限制单文件 `64 MiB`、单边 `12,000 px`、总像素 `36 MP` 与最大放大倍率 `8.0×`，拦截截断坏图与 `DecompressionBombWarning`。
- **多色彩模式保真**：`I;16` / `I` / `F` 线性量化防过曝截断，`RGBA`/`LA`/`PA` 安全合底，`CMYK` 自动转 `RGB`。
- **防覆写与重解析点防御**：拒绝原地目录/文件覆盖、硬链接别名、`--json-out` 冲突及符号链接/NTFS Junction（退出码 `2`）；离线 HTML 报告零 CDN、零 `#000000` 并脱敏绝对路径。

---

<details>
<summary>English Documentation</summary>

# OpticalClean

Offline **e-commerce apparel photography 2D FFT adaptive moiré suppression, optical purple/green edge defringing, and anti-ringing upscale engine** built solely with `Pillow + NumPy` and the Python 3.12 standard library (zero OpenCV, zero heavy ML models, zero network access).

Repository: [https://github.com/3090568928-hub/OpticalClean](https://github.com/3090568928-hub/OpticalClean)

## Processing Pipeline

```mermaid
flowchart LR
    A["Input Image (PNG / JPG / WebP / TIFF)"] --> B["Safe Loader (36MP / 64MiB / I;16 Linear)"]
    B --> C["remove_moire: Frozen L* + Moisan 2D FFT CFAR Notch"]
    C --> D["remove_fringing: 1-5px Edge Band Tangent Defringe"]
    D --> E["upscale_clean: Optional Anti-Ringing Lanczos"]
    E --> F["Safe Output + 300% Zoom HTML / Sheet Report"]
```

## Key Capabilities & Benchmarks

- **Moisan (2011) 2D FFT Adaptive Moiré Suppression (`remove_moire`)**: Freezes D65 CIE `L*` to lock yarn sharpness while suppressing periodic chroma rainbow interference with dual-scale annular CFAR + radial median baselines and luminance-guided edge gating (`-96.6%` peak energy reduction, `luma_hf_corr >= 0.99`, zero collar bleed).
- **Edge-Band Optical Defringing (`remove_fringing`)**: Targets only 1–5 px bands along high-contrast luminance edges, comparing against non-edge baselines to leave solid purple/green garments untouched (`-77.6%` fringe reduction, `non_edge_changed_pct == 0.0%`).
- **Anti-Ringing Upscale (`upscale_clean`)**: Lanczos-3 resampling clamped by a bilinear 3×3 convex hull with bounded luminance-only unsharp masking to eliminate white halo overshoot.
- **Self-Contained Deep Slate-Blue Reports**: Interactive 300% before/after slider HTML report and `--sheet` strip showing 8× delta heatmap, before/after 2D FFT chroma spectra, notch mask, and fringe mask.

## Quick Start

```bash
pip install -r requirements.txt

python -B optical_clean.py --version
python -B optical_clean.py --help

# Generate a deterministic synthetic apparel stress sample
python -B optical_clean.py make-stress --out ./out/stress.png --width 640 --height 640

# Clean single file with 300% comparison sheet + interactive HTML report
python -B optical_clean.py clean --in ./out/stress.png --out-dir ./out/cleaned --moire 0.7 --defringe 0.7 --sheet --html ./out/report.html --json

# Batch clean directory with optional 2x anti-ringing upscale
python -B optical_clean.py clean --in ./photos --out-dir ./photos_clean --upscale 2.0 --json-out ./out/batch.json
```

## Security & Robustness

- **Resource Ceilings**: `64 MiB` max file size, `12,000 px` max dimension, `36 MP` pixel cap, `8.0×` max upscale factor, and `DecompressionBombWarning` escalation.
- **Mode Fidelity**: Linear `I;16`/`I`/`F` scaling without white clipping, safe alpha-to-white compositing for `RGBA`/`LA`/`PA`, and `CMYK` conversion.
- **Overwrite & Link Defense**: Refuses in-place directory/file overwrites, hardlink aliases, `--json-out` collisions, symlinks, and Windows NTFS junctions/reparse points (Exit `2`).
- **Report Hygiene**: `#0f172a` / `#162033` palette, zero CDN/external URLs, zero `#000000`, zero `setInterval`, full XSS escaping, and Windows/UNC/Unix path redaction.

## Testing

```bash
python -B -m compileall -q optical_clean.py tests
python -B -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)

</details>
