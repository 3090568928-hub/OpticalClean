# 光学去摩尔纹与去紫边引擎（OpticalClean）

[![CI](https://github.com/3090568928-hub/OpticalClean/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/OpticalClean/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-38bdf8)
![Deps Pillow + NumPy](https://img.shields.io/badge/deps-Pillow%20%2B%20NumPy-10b981)
![License MIT](https://img.shields.io/badge/license-MIT-64748b)

**专为服装商拍打造的离线光学修复引擎：冻住衣服纱线清晰度去掉彩色彩虹摩尔纹，精准消除高对比边缘紫/绿边且绝不误伤紫色/绿色衣服本体。**

仅依赖轻量的 `Pillow + NumPy` 与 Python 3.12 标准库——零 OpenCV、零大模型、零联网。仓库地址：[https://github.com/3090568928-hub/OpticalClean](https://github.com/3090568928-hub/OpticalClean)

---

## 它能帮你干什么

- **冻住织物细节去摩尔纹（`-96.6%` 尖峰能量）**：在 D65 CIE Lab 空间严格锁死亮度通道 `L*`，只用 Moisan (2011) 周期平滑分解和 2D FFT 双尺度环形 CFAR 高斯陷波处理色度 `a*`/`b*`，去完彩虹伪色后纱线纹理照样锐利，且不向纯白翻领渗色。
- **只删边缘紫/绿边，绝不误伤衣服本体（`-77.6%` 色散能量）**：把检测严格锁在高对比亮度边界 1–5 像素窄带内，并与邻域非边缘基线比对——纯紫色毛衣、纯绿色卫衣主体内部像素零改动，非边缘区域改动率 `0.00%`。
- **抗光晕非振铃放大（`upscale_clean`）**：Lanczos-3 高解析度缩放叠加双线性凸包络钳位和亮度限幅微锐化，放大细节清晰但边缘不炸白边。
- **生成 300% 局部滑块交互对比报告**：一键导出深蓝灰单文件 HTML 报告与 `--sheet` 拼图（含 300% 前后滑块、8× 差异热力图、修复前后 2D FFT 频谱与陷波/紫边掩码），断网双击即看。

### 关键实测指标

| 模块 | 核心指标 | 实测表现 |
| :--- | :--- | :--- |
| `remove_moire` | 摩尔纹频域尖峰能量降幅 | **`-96.6%`**（合成压力样图基准） |
| `remove_moire` | 亮度高频纹理保留相关系数 `luma_hf_corr` | **`>= 0.99`**（严格冻结 `L*` 通道） |
| `remove_fringing` | 高对比边缘紫/绿边综合降幅 | **`-77.6%`**（边缘 1–5 px 窄带精准替换） |
| `remove_fringing` | 非边缘区域像素改动率 | **`0.00%`**（阈值 `< 1.0%`） |
| `upscale_clean` | 高对比阶跃边 Halo 过冲 | 钳位收敛至近零振铃白边 |

---

## 30 秒上手

```bash
# 安装轻量依赖（仅 Pillow + NumPy）
pip install -r requirements.txt

# 查看版本与帮助
python -B optical_clean.py --version
python -B optical_clean.py --help

# 1. 生成一张带人工彩虹摩尔纹与紫/绿边的极端压力测试图（含紫色织物对照块）
python -B optical_clean.py make-stress --out ./out/stress.png --width 640 --height 640

# 2. 执行去摩尔纹 + 去紫/绿边，并输出 300% 拼图与交互式深蓝灰 HTML 报告
python -B optical_clean.py clean --in ./out/stress.png --out-dir ./out/cleaned --moire 0.7 --defringe 0.7 --sheet --html ./out/report.html --json

# 3. 批量处理整个目录并附带 2 倍抗光晕无振铃放大
python -B optical_clean.py clean --in ./photos --out-dir ./photos_clean --upscale 2.0 --json-out ./out/batch.json

# 运行离线单元测试（无需外部素材）
python -B -m compileall -q optical_clean.py tests
python -B -m unittest discover -s tests -v
```

---

## 工作原理

```mermaid
flowchart LR
    A["输入商拍图 (PNG / JPG / WebP / TIFF)"] --> B["安全加载与归一化 (36MP / 64MiB / I;16 线性量化)"]
    B --> C["remove_moire: Lab L* 冻结与 Moisan 2D FFT 自适应陷波"]
    C --> D["remove_fringing: 1-5px 边缘窄带切线/同侧色度替换"]
    D --> E["upscale_clean: 可选抗振铃 Lanczos 放大"]
    E --> F["防覆写原子落盘与深蓝灰 300% 交互 HTML / Sheet 报告"]
```

---

## 安全与隐私边界

- **防解压炸弹与放大 DoS**：硬限制单文件 `64 MiB`、单边 `12,000 px`、总像素 `36 MP`、最大放大倍率 `8.0×`（输出像素同样受 `36 MP` 上限约束），并拦截截断坏图与 `DecompressionBombWarning`。
- **16-bit 与多色彩模式保真**：`I;16` 线性量化防全白过曝截断，`RGBA`/`LA`/`PA` 安全铺纯白棚拍底，`CMYK` 正常转 `RGB`。
- **防原地覆写与重解析点穿越**：严格拒绝输出目录等于源目录、输出/硬链接/`--json-out` 指向源图，以及任何符号链接或 Windows NTFS Junction 重解析点（退出码 `2`）。
- **离线深蓝灰报告**：主题 `#0f172a` / `#162033`，零外网 CDN、零纯黑 `#000000`、零 `setInterval`，完整 `html.escape` XSS 转义并自动脱敏 Windows / UNC / Unix 绝对路径。
- **开源协议**：[MIT License](LICENSE)。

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
