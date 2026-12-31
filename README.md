# 光学去摩尔纹与去紫边引擎（OpticalClean）

> 面向服装商拍与微距纺织品的离线 2D FFT 自适应去摩尔纹、窄带边缘去色散及抗振铃放大引擎，仅依赖 `Pillow` 与 `NumPy`。

[![CI](https://github.com/3090568928-hub/OpticalClean/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/OpticalClean/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.0-2563eb)](CHANGELOG.md)
[![Runtime](https://img.shields.io/badge/python-3.12%2B%20%7C%20Pillow%20%2B%20NumPy-0f766e)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-475569)](LICENSE)

细密针织、斜纹面料与高分辨率传感器叠加拍摄时极易产生彩虹色摩尔纹，高对比领口与边缘则常见光学紫边/绿边色散。传统空域模糊在消除彩纹的同时往往破坏纱线清晰度。OpticalClean 在纯离线、零 OpenCV、零深度学习权重的环境下，结合 D65 CIE `L*a*b*` 亮度冻结、Moisan (2011) 周期平滑 2D FFT 分解与窄带边缘切向修复，在保留纹理锐度的前提下精准抑制周期色差与色散伪影。

## 目录导航

- [处理流水线](#处理流水线)
- [核心功能与算法详解](#核心功能与算法详解)
- [安装与完整 CLI 速查](#安装与完整-cli-速查)
- [设计原则与安全边界](#设计原则与安全边界)
- [项目目录结构](#项目目录结构)
- [离线测试与验证](#离线测试与验证)
- [常见问题与排障](#常见问题与排障)
- [开源协议与英文摘要](#开源协议与英文摘要)

---

## 处理流水线

```mermaid
flowchart LR
    A["输入图像 (PNG / JPG / WebP / TIFF)"] --> B["安全加载器 (64MiB / 12000px / 36MP / I;16 线性量化)"]
    B --> C["remove_moire (冻结 D65 L* + Moisan 2D FFT CFAR 陷波)"]
    C --> D["remove_fringing (1-5px 边缘窄带去紫/绿边)"]
    D --> E["upscale_clean (可选 Lanczos-3 凸包络抗振铃放大)"]
    E --> F["安全输出 (防重解析点覆写 + 300% HTML / 拼图 / JSON)"]
```

---

## 核心功能与算法详解

### 1. 冻结亮度 2D FFT 自适应去摩尔纹（`remove_moire`）

- **亮度锁死机制**：将输入 RGB 转换至 D65 CIE `L*a*b*` 空间（`rgb_to_lab` / `lab_to_rgb`），全程冻结 `L*` 亮度通道不动，仅对色度 `a*`、`b*` 执行频域分析与抑制，确保织物经纬纱线与微距细节零损失（`compute_luma_hf_corr` 实测高频亮度相关性 `luma_hf_corr >= 0.99`）。
- **周期平滑分解与双尺度陷波**：调用 `periodic_smooth_decompose` 落实 Moisan (2011) 周期加平滑分解，消除图像边界截断引起的十字频谱泄漏；在周期分量上执行双尺度环形 CFAR 与径向中值基线检测，生成共轭对称高斯陷波掩码，仅削弱异常周期尖峰而不损害常规色彩。
- **亮度引导空域门控**：将频域抑制残差通过 `guided_filter_gray` 与 `L*` 边缘结构耦合，避免在衣领与背景交界处产生溢色串边。

### 2. 窄带高对比边缘去紫/绿边（`remove_fringing`）

- **精准边缘带定位**：基于 `sobel_grad` 计算亮度边界强度，仅在强对比边界外侧 `1–5 px` 窄带内检测异常色度。
- **非边缘基线保护**：与邻域非边缘区域基线对比后再执行切向干净像素替换，避免误伤大面积纯紫色或纯绿色服装主体。

### 3. 抗振铃微细节放大（`upscale_clean`）

- 采用 Lanczos-3 重采样获取锐利基础轮廓，再以双线性 `3×3` 邻域凸包络（`separable_min` / `separable_max`）钳位阶跃边缘过冲，抑制典型锐化产生的白边光晕，最后叠加限幅纯亮度微锐化（`--upscale-sharpen`，默认 `0.45`）。

### 4. 300% 交互对比报告与拼图（`build_compare_sheet` / `render_html_report`）

- **`--sheet` 对比拼图**：自动定位显著纹理与色散 ROI（边长由 `--crop-size` 控制，默认 `160`），输出 300% 放大前后对照、8× 差异热力图及修复前后 2D FFT 色度频谱 PNG。
- **`--html` 离线交互报告**：深蓝灰 `#0f172a` / `#162033` 单页自包含 HTML，内置前后拖拽滑块、频谱与陷波/色散掩码视图，零外网 CDN 请求、零纯黑底、零定时轮询。

| 模块函数 | 核心原理 | 基准参考表现 |
| :--- | :--- | :--- |
| `remove_moire` | 冻结 `L*` + Moisan 2D FFT + 双尺度环形 CFAR 陷波 + 引导滤波 | 合成基准尖峰能量降幅 `-96.6%`，`luma_hf_corr >= 0.99` |
| `remove_fringing` | `1–5 px` 高对比边界窄带检测 + 非边缘基线比对 + 切向替换 | 基准色散降幅 `-77.6%`，非边缘纯紫/纯绿改动率 `0.00%` |
| `upscale_clean` | Lanczos-3 + 双线性 `3×3` 凸包络钳位 + 限幅亮度微锐化 | 抑制高对比阶跃边缘振铃白边，最高支持 `8.0×`（受 `36 MP` 限制） |
| `generate_stress_sample` | 合成确定性彩虹摩尔纹、紫/绿边与纯色对照块 | 用于回归基准测试与离线算法对比验证 |

---

## 安装与完整 CLI 速查

### 安装运行时依赖

需要 Python `3.12+`，仅依赖 `Pillow>=10.0` 与 `numpy>=1.26`（无需 OpenCV 或 GPU）：

```bash
git clone https://github.com/3090568928-hub/OpticalClean.git
cd OpticalClean
python -m pip install -r requirements.txt
python -B optical_clean.py --version
```

如需注册命令行别名 `optical-clean`（可选）：

```bash
python -m pip install --no-build-isolation --no-deps -e .
optical-clean --help
```

### 全局选项与子命令参数表

| 子命令 | 参数 | 默认值 / 约束 | 说明 |
| :--- | :--- | :--- | :--- |
| 全局 | `--version` / `--help` | — | 查看版本号（`1.0.0`）或帮助信息 |
| `clean` | `--in <paths...>` | 必填 | 一个或多个输入图片文件或目录 |
| `clean` | `--out-dir <dir>` | 必填 | 输出目录（禁止与源目录相同，防原地覆写） |
| `clean` | `--moire <float>` | `0.7` | 2D 频域抗摩尔纹强度，范围 `0.0~1.0` |
| `clean` | `--defringe <float>` | `0.7` | 高对比边缘去紫/绿边强度，范围 `0.0~1.0` |
| `clean` | `--upscale <float>` | `1.0` | 可选非振铃放大倍率（最大 `8.0`，受 `36 MP` 约束） |
| `clean` | `--upscale-sharpen <float>` | `0.45` | 非振铃放大微锐化强度 |
| `clean` | `--crop-size <int>` | `160` | 300% 放大局部裁切 ROI 边长（像素） |
| `clean` | `--sheet` | 关闭 | 为每张图生成 300% 放大与频谱对比拼图 PNG |
| `clean` | `--html <path>` | 空 | 输出自包含深蓝灰 300% 前后对比 HTML 报告路径 |
| `clean` | `--json` | 关闭 | 将结构化 JSON 摘要输出至 stdout |
| `clean` | `--json-out <path>` | 空 | 同时将结构化 JSON 写入指定文件 |
| `make-stress` | `--out <png>` | 必填 | 生成合成压力测试图 PNG 的输出路径 |
| `make-stress` | `--width <int>` | `640` | 测试图宽度（受 `12,000 px` 与 `36 MP` 上限约束） |
| `make-stress` | `--height <int>` | `640` | 测试图高度（受 `12,000 px` 与 `36 MP` 上限约束） |
| `make-stress` | `--json` | 关闭 | 输出包含图像哈希与注入参数的结构化 JSON |

### 典型实战命令

```bash
# 1. 生成 640x640 含人工彩虹摩尔纹、紫/绿边与纯紫对照块的合成测试图
python -B optical_clean.py make-stress --out ./out/stress.png --width 640 --height 640 --json

# 2. 单图执行去摩尔纹 + 去紫/绿边，并导出 300% 拼图与交互对比 HTML 报告
python -B optical_clean.py clean --in ./out/stress.png --out-dir ./out/cleaned \
  --moire 0.7 --defringe 0.7 --crop-size 160 \
  --sheet --html ./out/report.html --json

# 3. 批量处理目录并执行 2 倍抗振铃放大，同时落盘 JSON 报告
python -B optical_clean.py clean --in ./photos --out-dir ./photos_clean \
  --upscale 2.0 --upscale-sharpen 0.45 --json-out ./out/batch.json
```

### 退出码语义

| 退出码 | 含义 |
| :---: | :--- |
| `0` | 执行成功，全部输出文件与报告写入完成 |
| `2` | 参数非法、超过资源上限、损坏/不支持图片、原地覆写冲突、硬链接别名或检测到符号链接/NTFS 重解析点 |

---

## 设计原则与安全边界

- **资源上限与防解压炸弹**：硬性限制单文件 `64 MiB`（`MAX_IMAGE_FILE_BYTES`）、单边 `12,000 px`（`MAX_IMAGE_DIMENSION`）、总像素 `36 MP`（`MAX_IMAGE_PIXELS`）与最大放大倍率 `8.0×`（`MAX_UPSCALE_FACTOR`），并将 `Image.DecompressionBombWarning` 升级为拦截异常。
- **多色彩模式保真转换**：`I;16`、`I`、`F` 高位深灰度采用线性量化防止过曝截断；`RGBA`、`LA`、`PA` 透明图安全合成白底；`CMYK` 自动转 `RGB`。
- **防覆写与重解析点防御**：拒绝源/输出目录重合、单文件原地覆盖、硬链接别名及 `--json-out` 目标冲突；在读写前后通过 `is_reparse_or_symlink` / `has_unsafe_reparse_path` 拦截符号链接与 Windows NTFS 重解析点（`FILE_ATTRIBUTE_REPARSE_POINT = 0x0400`）。
- **离线报告卫生与路径脱敏**：HTML 报告零 CDN/外部链接、零 `#000000` 纯黑背景、零 `setInterval`、全量转义动态字段，并在报告与错误输出中脱敏绝对路径（`sanitize_message` / `sanitize_label`）。
- **已知边界**：面向周期性纺织摩尔纹与高对比边缘色散；对于非周期随机彩色噪点或严重失焦模糊，建议配合专用降噪/修复流程处理。

---

## 项目目录结构

```text
OpticalClean/
├── .github/workflows/ci.yml      # ubuntu-latest + windows-latest Python 3.12 CI
├── .gitignore
├── CHANGELOG.md                  # v1.0.0 变更记录
├── LICENSE                       # MIT 许可证
├── README.md                     # 项目首页文档
├── optical_clean.py              # 核心算法、资源安全门禁、报告渲染与 CLI 入口
├── pyproject.toml                # 包元数据与 optical-clean 命令行入口
├── requirements.txt              # 运行时依赖（Pillow>=10.0, numpy>=1.26）
└── tests/
    ├── __init__.py
    ├── test_optical_clean.py     # 25 项算法、保真与安全边界离线单测
    └── test_privacy.py           # 4 项结构化隐私与二进制卫生门禁
```

---

## 离线测试与验证

CI 在 `ubuntu-latest` 与 `windows-latest`（Python `3.12`）下执行字节编译、全部 **29** 项离线单测与 CLI 冒烟校验：

```bash
python -B -m compileall -q optical_clean.py tests
python -B -m unittest discover -s tests -v
python -B optical_clean.py --version
python -B optical_clean.py --help
```

测试全部使用内存或临时目录合成图像，无需提交二进制样本图片，也无需联网。

---

## 常见问题与排障

| 现象 | 排查与解决方法 |
| :--- | :--- |
| 报错退出码 `2` 并提示尺寸/像素超限 | 超过 `64 MiB` / `12,000 px` / `36 MP` 安全上限；请先裁剪或缩放原图，或调低 `--upscale` 倍率。 |
| 报错拒绝原地覆写或路径包含链接 | 将 `--out-dir` 指定为独立于 `--in` 的普通目录，并确保输入/输出路径链不包含符号链接或 NTFS Junction。 |
| 纯紫/纯绿衣物色彩是否会被误消 | `remove_fringing` 仅处理高对比边界 `1–5 px` 窄带，并对比非边缘基线；非边缘主体改动率为 `0.00%`。 |
| 处理大图时耗时偏高 | Moisan 2D FFT 为浮点运算，大分辨率图可适当按需处理或使用 `clean` 批量分片执行。 |

---

## 开源协议与英文摘要

本项目采用 [MIT License](LICENSE) 开源发布。

<details>
<summary>English Documentation</summary>

# OpticalClean v1.0.0

Offline e-commerce apparel photography **2D FFT adaptive moiré suppression, optical purple/green edge defringing, and anti-ringing upscale engine** built solely with `Pillow>=10.0`, `numpy>=1.26`, and Python `3.12+` standard library (zero OpenCV, zero ML models, zero network access).

Repository: [https://github.com/3090568928-hub/OpticalClean](https://github.com/3090568928-hub/OpticalClean)

## Key Capabilities

- **`remove_moire`**: Freezes D65 CIE `L*` to preserve yarn sharpness while suppressing periodic chroma rainbow interference using Moisan (2011) periodic-plus-smooth decomposition, dual-scale annular CFAR Gaussian notches, and luminance-guided edge gating (`-96.6%` peak energy reduction, `luma_hf_corr >= 0.99`).
- **`remove_fringing`**: Restricts optical defringing to 1–5 px high-contrast luminance edge bands and compares against non-edge baselines (`-77.6%` fringe reduction, `non_edge_changed_pct == 0.0%`).
- **`upscale_clean`**: Lanczos-3 resampling clamped by a bilinear 3×3 convex hull with bounded luminance unsharp masking (`--upscale-sharpen 0.45`, up to `8.0×` within `36 MP`).
- **Reporting**: 300% zoom `--sheet` PNG strips and self-contained `#0f172a` / `#162033` `--html` slider reports with 8× delta heatmap and before/after 2D FFT spectra.

## CLI & Testing

```bash
pip install -r requirements.txt
python -B optical_clean.py make-stress --out ./out/stress.png --width 640 --height 640
python -B optical_clean.py clean --in ./out/stress.png --out-dir ./out/cleaned --moire 0.7 --defringe 0.7 --sheet --html ./out/report.html --json
python -B -m unittest discover -s tests -v
```

Security ceilings: `64 MiB` max file size, `12,000 px` max side, `36 MP` pixel ceiling, `8.0×` max upscale, `I;16`/`I`/`F` linear scaling, overwrite/hardlink/reparse-point refusal (Exit `2`). Licensed under [MIT](LICENSE).

</details>
