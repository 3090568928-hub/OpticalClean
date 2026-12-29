#!/usr/bin/env python3
"""
optical_clean.py — 服装商拍 2D 频域抗摩尔纹与光学去紫边实验室引擎

纯 Python 3.12 + NumPy + Pillow 实现（零新增依赖、零模型占用、零字节码落盘）：
  1. remove_moire     : D65 CIE Lab 空间严格冻结 L* 亮度通道 + Moisan 周期平滑分解 +
                        2D FFT 联合色度双尺度环形 CFAR/径向基线自适应高斯陷波 +
                        高梯度针织纹理区导向色度平滑。
  2. remove_fringing  : 高对比度亮度边缘窄带 (1~5 px) 紫边/绿边孤立色散尖峰检测
                        （非边缘基准对比防误伤紫色/绿色服装主体）+ 沿边缘切线/同侧无色散邻域真实色度替换。
  3. upscale_clean    : 抗振铃 Lanczos 放大 + 亮度高光/局部极值限幅反锐化（零 Halo 白边）。
  4. CLI & HTML Report: 支持单图/目录批量处理、防原地覆写 (Exit 2)、--sheet 拼接图、
                        --json 结构化输出及自包含深蓝灰 300% 放大前后对比 HTML 报告。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import base64
import hashlib
import html
import io
import json
import math
import os
import re
import stat
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VERSION = "1.0.0"
__version__ = VERSION
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
MAX_IMAGE_FILE_BYTES = 64 * 1024 * 1024  # 64 MB single-file input ceiling
MAX_IMAGE_DIMENSION = 12_000             # 12000 px max width/height (blocks 65535xN dimension DoS)
MAX_IMAGE_PIXELS = 36_000_000            # 36 MP hard pixel ceiling (~864 MB float64 Lab ceiling)
MAX_UPSCALE_FACTOR = 8.0                 # Max upscale multiplier (output also gated by MAX_IMAGE_PIXELS)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# ---------------------------------------------------------------------------
# D65 sRGB <-> CIE L*a*b* 精确矩阵与常量 (IEC 61966-2-1, 2-deg D65)
# ---------------------------------------------------------------------------
_M_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_M_XYZ_TO_RGB = np.linalg.inv(_M_RGB_TO_XYZ)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_LAB_EPS = 216.0 / 24389.0  # (6/29)^3
_LAB_KAPPA = 24389.0 / 27.0  # (29/3)^3
_LAB_DELTA = 6.0 / 29.0

# 256 级精确 sRGB -> Linear RGB 查表 LUT（严格等价 IEC 61966-2-1，避免每像素做幂运算）
_SRGB_U8_NORM = np.arange(256, dtype=np.float64) / 255.0
_SRGB_TO_LIN_LUT = np.where(
    _SRGB_U8_NORM <= 0.04045,
    _SRGB_U8_NORM / 12.92,
    np.power((_SRGB_U8_NORM + 0.055) / 1.055, 2.4),
)


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h < 1 or w < 1:
        raise ValueError(f"Invalid zero-dimension image shape {arr.shape}")
    if h > MAX_IMAGE_DIMENSION or w > MAX_IMAGE_DIMENSION:
        raise ValueError(f"Image dimensions {w}x{h} exceed maximum {MAX_IMAGE_DIMENSION}")
    if h * w > MAX_IMAGE_PIXELS:
        raise ValueError(f"Image pixel count {w * h} exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr


def _pil_to_rgb_uint8(im: Image.Image) -> np.ndarray:
    """将任意 Pillow 图像模式（含 I;16 / I / F / CMYK / RGBA / P）安全保真归一化为 uint8 RGB。"""
    w, h = int(im.width), int(im.height)
    if w < 1 or h < 1:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")
    if w > MAX_IMAGE_DIMENSION or h > MAX_IMAGE_DIMENSION:
        raise ValueError(f"Image dimensions {w}x{h} exceed maximum {MAX_IMAGE_DIMENSION}")
    if w * h > MAX_IMAGE_PIXELS:
        raise ValueError(f"Image pixel count {w * h} exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})")

    mode = im.mode
    if mode.startswith("I;16") or mode == "I":
        arr_i = np.asarray(im.convert("I"), dtype=np.float64)
        max_v = float(arr_i.max()) if arr_i.size > 0 else 0.0
        if max_v > 255.0:
            scale = 257.0 if max_v <= 65535.0 else (max_v / 255.0)
            g = np.clip(np.rint(arr_i / scale), 0, 255).astype(np.uint8)
        else:
            g = np.clip(np.rint(arr_i), 0, 255).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)

    if mode == "F":
        arr_f = np.nan_to_num(np.asarray(im, dtype=np.float64), nan=0.0, posinf=255.0, neginf=0.0)
        if arr_f.size > 0 and float(arr_f.max()) <= 1.0 + 1e-3 and float(arr_f.min()) >= -1e-3:
            g = np.clip(np.rint(arr_f * 255.0), 0, 255).astype(np.uint8)
        else:
            g = np.clip(np.rint(arr_f), 0, 255).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)

    if mode == "P" and "transparency" in im.info:
        im = im.convert("RGBA")
        mode = "RGBA"

    if mode in ("RGBA", "LA", "RGBa", "La", "PA"):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(bg, dtype=np.uint8)

    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """将 uint8 RGB (H, W, 3) 精确转换到 D65 CIE Lab float64 (H, W, 3)。"""
    arr_u8 = _ensure_rgb_uint8(rgb_u8)
    lin = _SRGB_TO_LIN_LUT[arr_u8]
    xyz = np.tensordot(lin, _M_RGB_TO_XYZ.T, axes=([2], [0]))
    xyz_n = xyz / _D65_WHITE
    f = np.where(
        xyz_n > _LAB_EPS,
        np.cbrt(np.maximum(xyz_n, 0.0)),
        (_LAB_KAPPA * xyz_n + 16.0) / 116.0,
    )
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """将 D65 CIE Lab float64 (H, W, 3) 精确逆变换回 uint8 RGB (H, W, 3)。"""
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    xr = np.where(fx > _LAB_DELTA, fx**3, (116.0 * fx - 16.0) / _LAB_KAPPA)
    yr = np.where(L > _LAB_KAPPA * _LAB_EPS, fy**3, L / _LAB_KAPPA)
    zr = np.where(fz > _LAB_DELTA, fz**3, (116.0 * fz - 16.0) / _LAB_KAPPA)

    xyz = np.stack([xr * _D65_WHITE[0], yr * _D65_WHITE[1], zr * _D65_WHITE[2]], axis=-1)
    lin = np.tensordot(xyz, _M_XYZ_TO_RGB.T, axes=([2], [0]))
    lin = np.clip(lin, 0.0, 1.0)
    srgb = np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(np.maximum(lin, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 纯 NumPy 高速空间与频域基础算子 (O(HW) 积分图 / 可分离滤波 / Moisan 分解)
# ---------------------------------------------------------------------------
def box_sum(arr: np.ndarray, radius: int) -> np.ndarray:
    """O(HW) 2D 滑窗求和（边界 edge 延拓）。"""
    arr = np.asarray(arr, dtype=np.float64)
    if radius <= 0:
        return arr.copy()
    k = 2 * radius + 1
    p = np.pad(arr, ((radius, radius), (radius, radius)), mode="edge")
    cs = np.empty((p.shape[0] + 1, p.shape[1]), dtype=np.float64)
    cs[0, :] = 0.0
    np.cumsum(p, axis=0, out=cs[1:, :])
    v = cs[k:, :] - cs[:-k, :]
    cs2 = np.empty((v.shape[0], v.shape[1] + 1), dtype=np.float64)
    cs2[:, 0] = 0.0
    np.cumsum(v, axis=1, out=cs2[:, 1:])
    return cs2[:, k:] - cs2[:, :-k]


def box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
    """O(HW) 2D 滑窗均值。"""
    if radius <= 0:
        return np.asarray(arr, dtype=np.float64).copy()
    k = 2 * radius + 1
    return box_sum(arr, radius) / float(k * k)


def gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """纯 NumPy 可分离精确 2D 高斯模糊（reflect 边界）。"""
    data = np.asarray(arr, dtype=np.float64)
    if sigma <= 0.05:
        return data.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    h, w = data.shape
    pad_h = np.pad(data, ((radius, radius), (0, 0)), mode="reflect")
    tmp = np.zeros_like(data, dtype=np.float64)
    for i, weight in enumerate(kernel):
        tmp += weight * pad_h[i : i + h, :]

    pad_w = np.pad(tmp, ((0, 0), (radius, radius)), mode="reflect")
    out = np.zeros_like(data, dtype=np.float64)
    for i, weight in enumerate(kernel):
        out += weight * pad_w[:, i : i + w]
    return out


def separable_max(arr: np.ndarray, radius: int) -> np.ndarray:
    """纯 NumPy 可分离 2D 局部最大值（形态学灰度膨胀）。"""
    data = np.asarray(arr, dtype=np.float64)
    if radius <= 0:
        return data.copy()
    h, w = data.shape
    p = np.pad(data, ((radius, radius), (0, 0)), mode="edge")
    out = p[radius : radius + h].copy()
    for d in range(1, radius + 1):
        np.maximum(out, p[radius - d : radius - d + h], out=out)
        np.maximum(out, p[radius + d : radius + d + h], out=out)

    p2 = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
    res = p2[:, radius : radius + w].copy()
    for d in range(1, radius + 1):
        np.maximum(res, p2[:, radius - d : radius - d + w], out=res)
        np.maximum(res, p2[:, radius + d : radius + d + w], out=res)
    return res


def separable_min(arr: np.ndarray, radius: int) -> np.ndarray:
    """纯 NumPy 可分离 2D 局部最小值（形态学灰度腐蚀）。"""
    return -separable_max(-np.asarray(arr, dtype=np.float64), radius)


def sobel_grad(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """归一化 Sobel 梯度，返回 (gx, gy, mag)。"""
    p = np.pad(np.asarray(arr, dtype=np.float64), 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    mag = np.hypot(gx, gy)
    return gx, gy, mag


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """He et al. O(HW) 导向滤波（严格保大轮廓边界，平滑局部色度残余震荡）。"""
    I = np.asarray(guide, dtype=np.float64)
    p = np.asarray(src, dtype=np.float64)
    mean_I = box_mean(I, radius)
    mean_p = box_mean(p, radius)
    corr_I = box_mean(I * I, radius)
    corr_Ip = box_mean(I * p, radius)
    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = box_mean(a, radius)
    mean_b = box_mean(b, radius)
    return mean_a * I + mean_b


def periodic_smooth_decompose(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Moisan (2011) Periodic-plus-Smooth 分解：u = P + S。
    彻底消除 2D FFT 边界不连续导致的虚假十字亮线，使真实纯水平/垂直摩尔纹尖峰清晰分离。
    """
    u64 = np.asarray(u, dtype=np.float64)
    h, w = u64.shape
    v = np.zeros_like(u64)
    v[0, :] += u64[-1, :] - u64[0, :]
    v[-1, :] += u64[0, :] - u64[-1, :]
    v[:, 0] += u64[:, -1] - u64[:, 0]
    v[:, -1] += u64[:, 0] - u64[:, -1]

    V = np.fft.fft2(v)
    fy = np.arange(h, dtype=np.float64)[:, None]
    fx = np.arange(w, dtype=np.float64)[None, :]
    denom = 2.0 * np.cos(2.0 * math.pi * fy / h) + 2.0 * np.cos(2.0 * math.pi * fx / w) - 4.0
    denom[0, 0] = 1.0
    S_hat = V / denom
    S_hat[0, 0] = 0.0
    S = np.fft.ifft2(S_hat).real
    P = u64 - S
    return P, S


def _annular_cfar(log_mag: np.ndarray, guard: int, outer: int) -> tuple[np.ndarray, np.ndarray]:
    """
    O(HW) 2D 环形恒虚警率背景估计器 (Annular CFAR)。
    返回 (ring_mean, ring_std)，避免尖峰自身能量污染局部背景均值。
    """
    outer_area = float((2 * outer + 1) ** 2)
    guard_area = float((2 * guard + 1) ** 2)
    ring_area = max(1.0, outer_area - guard_area)

    sum_outer = box_sum(log_mag, outer)
    sum_guard = box_sum(log_mag, guard)
    ring_mean = (sum_outer - sum_guard) / ring_area

    sq = log_mag * log_mag
    sq_outer = box_sum(sq, outer)
    sq_guard = box_sum(sq, guard)
    ring_var = np.maximum((sq_outer - sq_guard) / ring_area - ring_mean * ring_mean, 0.0)
    ring_std = np.sqrt(ring_var)
    return ring_mean, ring_std


def _radial_median_baseline(log_mag: np.ndarray, r_norm: np.ndarray, n_bins: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """按同心圆环计算对数幅度谱的径向中位数与 MAD 基线（抗宽带弧形峰污染）。"""
    r_max = float(r_norm.max()) + 1e-9
    bin_idx = np.clip((r_norm / r_max * n_bins).astype(np.int32), 0, n_bins - 1)
    med_table = np.zeros(n_bins, dtype=np.float64)
    mad_table = np.full(n_bins, 0.25, dtype=np.float64)
    flat_idx = bin_idx.ravel()
    flat_val = log_mag.ravel()
    order = np.argsort(flat_idx, kind="mergesort")
    sorted_bins = flat_idx[order]
    sorted_vals = flat_val[order]
    starts = np.searchsorted(sorted_bins, np.arange(n_bins), side="left")
    ends = np.searchsorted(sorted_bins, np.arange(n_bins), side="right")
    for b in range(n_bins):
        s, e = int(starts[b]), int(ends[b])
        if e > s:
            seg = sorted_vals[s:e]
            med = float(np.median(seg))
            mad = float(np.median(np.abs(seg - med))) * 1.4826
            med_table[b] = med
            mad_table[b] = max(mad, 0.15)
    return med_table[bin_idx], mad_table[bin_idx]


def _symmetrize_fftshift(arr: np.ndarray) -> np.ndarray:
    """
    强制 fftshift 后的频谱掩码满足严格厄米特对称 G(-u, -v) = G(u, v)，
    保证 ifft2 结果严格为实数且零相位偏移。
    """
    h, w = arr.shape
    cy, cx = h // 2, w // 2
    ys = (2 * cy - np.arange(h)) % h
    xs = (2 * cx - np.arange(w)) % w
    sym = arr[np.ix_(ys, xs)]
    return 0.5 * (arr + sym)


def _compute_luma_hf_corr_from_L(L1: np.ndarray, L2: np.ndarray) -> float:
    hf1 = L1 - box_mean(L1, 2)
    hf2 = L2 - box_mean(L2, 2)
    v1 = hf1 - hf1.mean()
    v2 = hf2 - hf2.mean()
    denom = math.sqrt(float(np.sum(v1 * v1) * np.sum(v2 * v2)))
    if denom < 1e-12:
        return 1.0
    return float(np.clip(np.sum(v1 * v2) / denom, -1.0, 1.0))


def compute_luma_hf_corr(rgb_before: np.ndarray, rgb_after: np.ndarray) -> float:
    """计算亮度通道 L* 高频纹理（5x5 高通残差）的皮尔逊相关系数。"""
    L1 = rgb_to_lab(rgb_before)[..., 0]
    L2 = rgb_to_lab(rgb_after)[..., 0]
    return _compute_luma_hf_corr_from_L(L1, L2)


# ---------------------------------------------------------------------------
# 核心引擎 1：2D FFT 频域自适应抗摩尔纹引擎 (remove_moire)
# ---------------------------------------------------------------------------
def remove_moire(
    img: np.ndarray,
    strength: float = 0.7,
    return_debug: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    2D FFT 频域自适应抗摩尔纹引擎。
    - 转换到 D65 CIE Lab，严格冻结亮度 L* 零涂抹（保住 100% 针织/斜纹纱线清晰度）。
    - 仅对色度通道 a*, b* 执行 Moisan 周期分解 + 2D FFT 联合色度谱中高频周期尖峰检测 +
      平滑高斯陷波衰减 + 局部高梯度织物区色度导向平滑。
    - strength == 0.0 时严格零误差返回原图 (max_abs_diff == 0)。
    """
    t0 = time.perf_counter()
    rgb_orig = _ensure_rgb_uint8(img)
    strength = float(np.clip(strength, 0.0, 1.0))

    if strength <= 0.0:
        out = rgb_orig.copy()
        metrics: dict[str, Any] = {
            "strength": 0.0,
            "luma_hf_corr": 1.0,
            "moire_energy_reduction_pct": 0.0,
            "chroma_hf_energy_reduction_pct": 0.0,
            "detected_peak_count": 0,
            "peak_area_pct": 0.0,
            "max_abs_diff": 0,
            "mean_abs_diff": 0.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if return_debug:
            h, w = rgb_orig.shape[:2]
            metrics["_debug"] = {
                "spectrum_before": np.zeros((h, w), dtype=np.float64),
                "spectrum_after": np.zeros((h, w), dtype=np.float64),
                "notch_mask": np.zeros((h, w), dtype=np.float64),
                "moire_spatial_map": np.zeros((h, w), dtype=np.float64),
            }
        return out, metrics

    h, w = rgb_orig.shape[:2]
    lab = rgb_to_lab(rgb_orig)
    L_orig = lab[..., 0]
    a_orig = lab[..., 1]
    b_orig = lab[..., 2]

    # 1. Moisan 周期+平滑分解，彻底消除 FFT 十字边界伪影
    Pa, Sa = periodic_smooth_decompose(a_orig)
    Pb, Sb = periodic_smooth_decompose(b_orig)

    Fa = np.fft.fftshift(np.fft.fft2(Pa))
    Fb = np.fft.fftshift(np.fft.fft2(Pb))
    mag = np.hypot(np.abs(Fa), np.abs(Fb))
    log_mag = np.log1p(mag)

    # 2. 构造归一化频率网格并保护直流低频色块中心
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r_norm = np.hypot(fy, fx)
    cy, cx = h // 2, w // 2
    py = np.arange(h, dtype=np.float64)[:, None] - cy
    px = np.arange(w, dtype=np.float64)[None, :] - cx
    r_pix = np.hypot(py, px)

    # 严格排除低频直流色块中心（确保衣服大面积底色与自然光影色温不变）
    r_dc = 0.020
    pix_dc = max(5.0, min(14.0, 0.022 * min(h, w)))
    search_mask = (r_norm >= r_dc) & (r_pix >= pix_dc)

    # 3. 双尺度环形 CFAR + 径向中位数基线检测周期性彩色摩尔纹尖峰
    min_dim = min(h, w)
    g1 = 2 if min_dim < 256 else 3
    o1 = max(g1 + 5, min(15, min_dim // 20))
    g2 = max(4, min(7, min_dim // 48))
    o2 = max(g2 + 8, min(27, min_dim // 12))

    mean1, std1 = _annular_cfar(log_mag, g1, o1)
    mean2, std2 = _annular_cfar(log_mag, g2, o2)
    rad_med, rad_mad = _radial_median_baseline(log_mag, r_norm, n_bins=64)

    delta1 = log_mag - mean1
    z1 = delta1 / np.maximum(std1, 0.16)
    delta2 = log_mag - mean2
    z2 = delta2 / np.maximum(std2, 0.18)
    delta_rad = log_mag - rad_med
    z_rad = delta_rad / np.maximum(rad_mad, 0.18)

    # 自适应幅度绝对底噪：防止极度干净/纯色图中浮点残渣被当成尖峰
    noise_floor = max(55.0, 0.30 * math.sqrt(float(h * w)))
    above_floor = mag > noise_floor

    # 细尖峰（典型周期正弦/网点拍频）与展宽弧形峰（褶皱变频条纹）
    fine_peak = (z1 > 3.5) & (delta1 > 0.85) & (delta_rad > 0.65)
    broad_peak = (z2 > 3.6) & (delta2 > 0.90) & (z_rad > 3.8) & (delta_rad > 0.85)

    # 极窄十字轴带需严格经高信噪比局部 CFAR 验证，避免误伤水平/垂直正常挂杆或衣框直线
    near_axis = (np.abs(py) <= 2.5) | (np.abs(px) <= 2.5)
    raw_peak = search_mask & above_floor & np.where(near_axis, fine_peak & (z1 > 4.8) & (delta1 > 1.35), fine_peak | broad_peak)

    # 计算每个检出尖峰应压回的精确背景基线目标增益
    bg_log = np.minimum(mean1, mean2)
    bg_mag = np.expm1(np.maximum(bg_log, 0.0))
    excess_score = np.clip(
        np.maximum(
            (z1 - 3.0) / 2.6,
            np.maximum((z2 - 3.1) / 2.6, (z_rad - 3.5) / 2.8),
        ),
        0.0,
        1.0,
    )
    peak_core = np.where(raw_peak, np.maximum(excess_score, 0.60), 0.0)

    # 4. 构造平滑高斯陷波衰减掩码（零相位、共轭对称、防空域振铃）
    # 轻微膨胀尖峰核覆盖旁瓣能量，再施以平滑高斯过渡
    dilate_r = 1 if min_dim < 256 else 2
    peak_dilated = separable_max(peak_core, dilate_r)
    sigma_notch = 1.6 if min_dim < 256 else 2.2
    notch_weight = gaussian_blur_2d(peak_dilated, sigma_notch)
    # 归一化让尖峰核心区保持接近 1.0 的完整压制力度
    if notch_weight.max() > 1e-6:
        peak_norm = np.minimum(1.0, notch_weight / max(0.38, float(np.percentile(notch_weight[raw_peak], 50)) if np.any(raw_peak) else 1.0))
    else:
        peak_norm = notch_weight

    # 直流保护超巴特沃斯高通窗（严格保护低频色块中心）
    hp_window = 1.0 - np.exp(-0.5 * np.power(r_norm / r_dc, 4.0))
    hp_window = np.where(r_pix < pix_dc * 0.75, 0.0, hp_window)
    notch_mask = _symmetrize_fftshift(np.clip(peak_norm * hp_window, 0.0, 1.0))

    # 目标衰减比例：先用满额陷波提取纯净的全局周期性摩尔纹模板波形 (da, db)
    raw_atten = np.clip(1.0 - bg_mag / (mag + 1e-6), 0.0, 0.99)
    full_notch = np.clip(notch_mask * np.maximum(raw_atten, 0.92), 0.0, 0.99)
    gain_full = _symmetrize_fftshift(1.0 - full_notch)

    # 仅在检测到真实尖峰时应用 FFT 陷波 + 保边空间-频域局部最小二乘投影门控
    has_peaks = bool(np.any(raw_peak))
    if has_peaks:
        Pa_clean = np.fft.ifft2(np.fft.ifftshift(Fa * gain_full)).real
        Pb_clean = np.fft.ifft2(np.fft.ifftshift(Fb * gain_full)).real
        da = Pa - Pa_clean
        db = Pb - Pb_clean

        # 空间-频域局部最小二乘投影 (Edge-Aware Spatio-Spectral LS Projection)：
        # 1) 自动补偿局部衣身占比导致的全局 FFT 幅度稀释（衣服只占画面 40% 也能精准消尽摩尔纹）；
        # 2) 使用亮度引导保边滤波 + 本像素小窗色度波动存在性门控，彻底阻断白领/背景 1px 边界反相泄露！
        proj_r = max(7, min(14, min_dim // 32))
        ra = a_orig - box_mean(a_orig, proj_r)
        rb = b_orig - box_mean(b_orig, proj_r)
        da_zm = da - box_mean(da, proj_r)
        db_zm = db - box_mean(db, proj_r)

        num = box_mean(ra * da_zm + rb * db_zm, proj_r)
        den = box_mean(da_zm * da_zm + db_zm * db_zm, proj_r)
        energy_ok = den > 1.5
        beta_raw = np.where(energy_ok, num / (den + 2.0), 0.0)
        beta_clamped = np.clip(beta_raw, 0.0, 2.8)
        beta_gated = np.where(beta_clamped > 0.14, beta_clamped, 0.0)

        # 用亮度作为引导图对 beta 做保边平滑：在白领/深色针织布边界处严格截断不跨界渗透！
        L_norm = L_orig / 100.0
        beta_edge_aware = np.clip(guided_filter_gray(L_norm, beta_gated, radius=max(4, proj_r // 2), eps=0.0012), 0.0, 2.8)

        # 本像素极小窗（单层半径 2px 极差）色度活跃门控：纯白翻领/纯色背景距边界 >=3px 即严格归零，杜绝反相泄露！
        a_span = separable_max(a_orig, 2) - separable_min(a_orig, 2)
        b_span = separable_max(b_orig, 2) - separable_min(b_orig, 2)
        local_chroma_span = np.hypot(a_span, b_span)
        chroma_active_gate = np.clip((local_chroma_span - 1.6) / 4.2, 0.0, 1.0)
        beta_final = beta_edge_aware * chroma_active_gate

        # 按用户 strength 线性控制幅度消去比例（strength=0.75 -> ~77% 幅度即 ~95% 能量）
        amp_scale = min(0.98, strength * 1.04)
        a_fft = a_orig - (amp_scale * beta_final) * da_zm
        b_fft = b_orig - (amp_scale * beta_final) * db_zm
    else:
        a_fft = a_orig.copy()
        b_fft = b_orig.copy()
        notch_mask = np.zeros_like(notch_mask)

    # 5. 局部高梯度织物区域色度导向平滑（抑制弯曲褶皱处残余非平稳彩虹伪色，严守大轮廓边界）
    # 5.1 提取高频织物纹理区（高亮度高通局部能量高）
    L_hf = np.abs(L_orig - box_mean(L_orig, 2))
    tex_density = box_mean(L_hf, 5)
    tex_mask = np.clip((tex_density - 2.2) / 5.5, 0.0, 1.0)

    # 5.2 仅在存在局部色度振荡或 FFT 已经检出摩尔纹的高纹理区才介入，避免误碰干净彩色格子/印花
    a_hf_osc = np.abs(a_fft - box_mean(a_fft, 3))
    b_hf_osc = np.abs(b_fft - box_mean(b_fft, 3))
    chroma_osc = box_mean(np.hypot(a_hf_osc, b_hf_osc), 4)
    # 若 FFT 已经修改了局部空域色度，说明该处确属摩尔纹热区，适当放宽局部导向平滑权重
    fft_diff_map = np.hypot(a_fft - a_orig, b_fft - b_orig)
    fft_hotspot = np.clip(box_mean(fft_diff_map, 5) / 2.5, 0.0, 1.0)

    # 仅在「高频织物 + (色度异常振荡 或 FFT 热区)」区域施加保边导向平滑
    chroma_anom = np.clip((chroma_osc - 1.8) / 4.5, 0.0, 1.0)
    spatial_gate = tex_mask * np.maximum(fft_hotspot * 0.85, chroma_anom * (0.45 if has_peaks else 0.25))
    spatial_weight = np.clip(spatial_gate * (0.55 * strength), 0.0, 0.72)

    if float(spatial_weight.max()) > 0.02:
        # 使用轻度平滑的亮度作引导图：忽略单像素织物微条纹，但严格保留衣领/衣身/背景大边界！
        L_guide = gaussian_blur_2d(L_orig, 1.6) / 100.0
        gf_radius = 4 if min_dim < 512 else 6
        a_gf = guided_filter_gray(L_guide, a_fft, radius=gf_radius, eps=0.0025)
        b_gf = guided_filter_gray(L_guide, b_fft, radius=gf_radius, eps=0.0025)
        a_final = a_fft * (1.0 - spatial_weight) + a_gf * spatial_weight
        b_final = b_fft * (1.0 - spatial_weight) + b_gf * spatial_weight
    else:
        a_final = a_fft
        b_final = b_fft

    # 严格冻结 L* 通道回转 RGB
    lab_out = np.stack([L_orig, a_final, b_final], axis=-1)
    rgb_clean = lab_to_rgb(lab_out)

    # 6. 端到端客观量化指标（基于最终输出 uint8 RGB 重算，绝不虚报）
    lab_after = rgb_to_lab(rgb_clean)
    Pa_after, _ = periodic_smooth_decompose(lab_after[..., 1])
    Pb_after, _ = periodic_smooth_decompose(lab_after[..., 2])
    Fa_after = np.fft.fftshift(np.fft.fft2(Pa_after))
    Fb_after = np.fft.fftshift(np.fft.fft2(Pb_after))
    mag_after = np.hypot(np.abs(Fa_after), np.abs(Fb_after))

    # 6.1 亮度高频相关系数（直接复用 L_orig / lab_after[...,0]，避免重复色彩空间转换）
    luma_hf_corr = _compute_luma_hf_corr_from_L(L_orig, lab_after[..., 0])

    # 6.2 摩尔纹频域尖峰能量降幅（端到端实测）
    peak_support = (notch_mask > 0.15) & search_mask
    if np.any(peak_support):
        e_before = float(np.sum(mag[peak_support] ** 2))
        e_after = float(np.sum(mag_after[peak_support] ** 2))
        moire_energy_reduction_pct = max(0.0, (e_before - e_after) / max(e_before, 1e-12) * 100.0)
    else:
        moire_energy_reduction_pct = 0.0

    # 全中高频色度能量降幅（透明补充指标）
    e_hf_before = float(np.sum(mag[search_mask] ** 2))
    e_hf_after = float(np.sum(mag_after[search_mask] ** 2))
    chroma_hf_reduction_pct = max(0.0, (e_hf_before - e_hf_after) / max(e_hf_before, 1e-12) * 100.0)

    # 统计检出孤立尖峰连通数（粗略统计局部极大值数量，纯 NumPy 实现）
    if has_peaks:
        local_max_spec = separable_max(log_mag, 3)
        peak_centers = raw_peak & (log_mag >= local_max_spec - 1e-9)
        detected_peak_count = int(np.count_nonzero(peak_centers))
    else:
        detected_peak_count = 0

    abs_diff = np.abs(rgb_clean.astype(np.int16) - rgb_orig.astype(np.int16))
    metrics = {
        "strength": round(strength, 4),
        "luma_hf_corr": round(luma_hf_corr, 6),
        "moire_energy_reduction_pct": round(moire_energy_reduction_pct, 2),
        "chroma_hf_energy_reduction_pct": round(chroma_hf_reduction_pct, 2),
        "detected_peak_count": detected_peak_count,
        "peak_area_pct": round(float(np.count_nonzero(raw_peak)) / float(h * w) * 100.0, 4),
        "max_abs_diff": int(abs_diff.max()),
        "mean_abs_diff": round(float(abs_diff.mean()), 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if return_debug:
        moire_spatial_map = np.hypot(lab_after[..., 1] - a_orig, lab_after[..., 2] - b_orig)
        metrics["_debug"] = {
            "spectrum_before": log_mag,
            "spectrum_after": np.log1p(mag_after),
            "notch_mask": notch_mask,
            "moire_spatial_map": moire_spatial_map,
        }

    return rgb_clean, metrics


# ---------------------------------------------------------------------------
# 核心引擎 2：高对比边缘光学去紫边/绿边引擎 (remove_fringing)
# ---------------------------------------------------------------------------
def _bilinear_sample_sparse(arr: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """在指定浮点坐标数组 (ys, xs) 上对 2D 数组做高速双线性采样。"""
    h, w = arr.shape
    yc = np.clip(ys, 0.0, float(h - 1))
    xc = np.clip(xs, 0.0, float(w - 1))
    y0 = np.floor(yc).astype(np.intp)
    x0 = np.floor(xc).astype(np.intp)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = yc - y0
    wx = xc - x0
    return (
        arr[y0, x0] * (1.0 - wy) * (1.0 - wx)
        + arr[y0, x1] * (1.0 - wy) * wx
        + arr[y1, x0] * wy * (1.0 - wx)
        + arr[y1, x1] * wy * wx
    )


def _compute_fringe_scores(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """统一口径计算每像素光学紫色（高 R+B、低 G）与绿色（高 G、低 R+B）异常色散分值。"""
    rgb_f = rgb_u8.astype(np.float64) / 255.0
    R, G, B = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    rb_min = np.minimum(R, B)
    rb_max = np.maximum(R, B)
    rb_mean = 0.5 * (R + B)

    purple_excess = np.maximum(0.0, rb_min - G) * 0.60 + np.maximum(0.0, rb_mean - G) * 0.40
    purple_valid = (R > G + 0.025) & (B > G + 0.025)
    purple_balance = 1.0 - np.clip(np.abs(R - B) / (rb_max + 0.20), 0.0, 0.75)
    purple_score = np.where(purple_valid, purple_excess * (0.45 + 0.55 * purple_balance), 0.0)

    green_excess = np.maximum(0.0, G - rb_max) * 0.60 + np.maximum(0.0, G - rb_mean) * 0.40
    green_valid = (G > R + 0.025) & (G > B + 0.025)
    green_score = np.where(green_valid, green_excess, 0.0)
    return purple_score, green_score


def remove_fringing(
    img: np.ndarray,
    strength: float = 0.7,
    return_debug: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    高对比边缘光学去紫边/绿边引擎。
    - 检测显著亮度梯度边界 (|∇L| 与局部亮度反差)，构建严格 1~5 px 边缘窄带。
    - 在边缘窄带内精准定位紫色（高 R+B、低 G）与绿色（高 G、低 R+B）孤立色散尖峰，
      通过与周边非边缘色度基线对比，确保纯紫色/绿色服装主体及边界零误伤。
    - 仅在色散掩码区沿边缘切线与同侧无色散邻域采样真实色度替换并平滑去饱和，
      非边缘区域 100% 零改动 (non_edge_changed_pct == 0.0 < 1%)。
    """
    t0 = time.perf_counter()
    rgb_orig = _ensure_rgb_uint8(img)
    strength = float(np.clip(strength, 0.0, 1.0))

    if strength <= 0.0:
        out = rgb_orig.copy()
        metrics: dict[str, Any] = {
            "strength": 0.0,
            "fringe_pixels": 0,
            "fringe_area_pct": 0.0,
            "non_edge_changed_pct": 0.0,
            "purple_fringe_reduction_pct": 0.0,
            "green_fringe_reduction_pct": 0.0,
            "total_fringe_reduction_pct": 0.0,
            "luma_hf_corr": 1.0,
            "max_abs_diff": 0,
            "mean_abs_diff": 0.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if return_debug:
            h, w = rgb_orig.shape[:2]
            metrics["_debug"] = {
                "edge_band": np.zeros((h, w), dtype=np.float64),
                "fringe_mask": np.zeros((h, w), dtype=np.float64),
                "purple_score": np.zeros((h, w), dtype=np.float64),
                "green_score": np.zeros((h, w), dtype=np.float64),
            }
        return out, metrics

    h, w = rgb_orig.shape[:2]
    lab = rgb_to_lab(rgb_orig)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    # 1. 高亮度对比度边缘检测 + 严格 1~5 px 窄带构造
    gx, gy, grad_mag = sobel_grad(L)
    local_max_L = separable_max(L, 3)
    local_min_L = separable_min(L, 3)
    local_contrast = local_max_L - local_min_L

    # 显著高反差亮度边界核（如白衬衫领口、纯白棚拍与深色布料交界、金属高光边）
    edge_core = (grad_mag >= 10.5) & (local_contrast >= 20.0) & (local_max_L >= 42.0)

    # 窄带膨胀半径 3 px（总宽度落在 1~5 px 物理色散带，不蔓延至服装主体）
    core_f = edge_core.astype(np.float64)
    band_dilated_2 = separable_max(core_f, 2)
    band_dilated_4 = separable_max(core_f, 4)
    edge_band_bool = band_dilated_4 > 0.5
    # 柔和窄带权重：核心 2px 内权重 1.0，3~4px 过渡 0.72，5px 外严格 0.0
    edge_band_weight = np.where(
        band_dilated_2 > 0.5,
        1.0,
        np.where(edge_band_bool, 0.72, 0.0),
    )

    # 2. 光学紫色（高 R+B、低 G）与绿色（高 G、低 R+B）异常色散分值（统一前后对比口径）
    purple_score, green_score = _compute_fringe_scores(rgb_orig)

    # 3. 孤立色散尖峰验证（与邻域非边缘基线对比，彻底保护紫色/绿色衣服本体及其正常边界！）
    # 在边缘窄带以外（真正属于物体内部或背景的像素）统计局部色度存在情况
    non_edge_f = (~edge_band_bool).astype(np.float64)
    # 采样半径 8 px（覆盖距边缘 4~12 px 处的布料主体内部）
    base_r = 8
    # 非边缘区域的局部高分位近似：用非边缘局部最大值 + 非边缘局部均值组合判断
    # 若紧邻的物体主体本来就是紫衣服，则非边缘局部最大值与均值都会很高！
    non_edge_purple_max = separable_max(purple_score * non_edge_f, base_r)
    non_edge_green_max = separable_max(green_score * non_edge_f, base_r)

    non_edge_count = np.maximum(box_sum(non_edge_f, base_r), 1.0)
    non_edge_purple_mean = box_sum(purple_score * non_edge_f, base_r) / non_edge_count
    non_edge_green_mean = box_sum(green_score * non_edge_f, base_r) / non_edge_count

    # 物体固有紫色/绿色基线：若附近非边缘主体就是紫色/绿色，基线抬高，阻止误伤
    purple_ref_base = np.maximum(non_edge_purple_max * 0.80, non_edge_purple_mean * 1.8)
    green_ref_base = np.maximum(non_edge_green_max * 0.80, non_edge_green_mean * 1.8)

    purple_spike = np.maximum(0.0, purple_score - purple_ref_base)
    green_spike = np.maximum(0.0, green_score - green_ref_base)

    # 色散触发门槛（温和随 strength 调整，保证干净边缘零误触）
    thresh = 0.045 - 0.015 * strength  # strength=0.7 -> 0.0345, strength=1.0 -> 0.030
    purple_mask = np.clip((purple_spike - thresh) / 0.075, 0.0, 1.0) * edge_band_weight
    green_mask = np.clip((green_spike - thresh) / 0.075, 0.0, 1.0) * edge_band_weight

    # 对掩码在窄带内做轻微平滑避免硬阶跃，但严格裁回 edge_band_bool 保证非边缘 0 像素改动！
    raw_fringe = np.maximum(purple_mask, green_mask)
    fringe_mask = np.where(edge_band_bool, gaussian_blur_2d(raw_fringe, 0.8), 0.0)
    # 重新增强峰值，保证强色散核心能达到 1.0 充分替换
    fringe_mask = np.where(edge_band_bool, np.clip(np.maximum(raw_fringe, fringe_mask * 1.25), 0.0, 1.0), 0.0)

    active_idx = np.flatnonzero(fringe_mask > 0.02)
    if active_idx.size == 0:
        out = rgb_orig.copy()
        metrics = {
            "strength": round(strength, 4),
            "fringe_pixels": 0,
            "fringe_area_pct": 0.0,
            "non_edge_changed_pct": 0.0,
            "purple_fringe_reduction_pct": 0.0,
            "green_fringe_reduction_pct": 0.0,
            "total_fringe_reduction_pct": 0.0,
            "luma_hf_corr": 1.0,
            "max_abs_diff": 0,
            "mean_abs_diff": 0.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if return_debug:
            metrics["_debug"] = {
                "edge_band": edge_band_weight,
                "fringe_mask": fringe_mask,
                "purple_score": purple_score,
                "green_score": green_score,
            }
        return out, metrics

    # 4. 沿边缘切线 + 同侧无色散邻域采样真实色度替换（仅在稀疏掩码像素上极速运行）
    ys = (active_idx // w).astype(np.float64)
    xs = (active_idx % w).astype(np.float64)

    # 在稍平滑亮度上取稳定梯度方向（消除单像素噪声方向抖动）
    gx_s, gy_s, gmag_s = sobel_grad(gaussian_blur_2d(L, 1.0))
    nx = gx_s.ravel()[active_idx] / np.maximum(gmag_s.ravel()[active_idx], 1e-6)
    ny = gy_s.ravel()[active_idx] / np.maximum(gmag_s.ravel()[active_idx], 1e-6)
    # 边缘切线方向 t = (-ny, nx)
    tx = -ny
    ty = nx

    L_cur = L.ravel()[active_idx]
    a_cur = a.ravel()[active_idx]
    b_cur = b.ravel()[active_idx]
    clean_confidence = np.clip(1.0 - fringe_mask * 1.4, 0.0, 1.0) * np.clip(1.0 - (purple_score + green_score) * 4.0, 0.0, 1.0)

    a_acc = np.zeros_like(a_cur)
    b_acc = np.zeros_like(b_cur)
    w_acc = np.zeros_like(a_cur)

    sigma_L = 18.0
    # 4.1 优先沿正负切线方向采样（保持边缘沿线自然色彩连续）
    for dist, dir_w in ((2.0, 1.2), (4.0, 1.0), (7.0, 0.75)):
        for sign in (-1.0, 1.0):
            sy = ys + sign * dist * ty
            sx = xs + sign * dist * tx
            c_conf = _bilinear_sample_sparse(clean_confidence, sy, sx)
            L_s = _bilinear_sample_sparse(L, sy, sx)
            luma_w = np.exp(-0.5 * ((L_s - L_cur) / sigma_L) ** 2)
            wt = dir_w * c_conf * luma_w
            a_acc += wt * _bilinear_sample_sparse(a, sy, sx)
            b_acc += wt * _bilinear_sample_sparse(b, sy, sx)
            w_acc += wt

    # 4.2 沿正负法向采样无色散同侧邻域（解决长连续紫边上切线邻居同为紫边的情况）
    for dist, dir_w in ((3.0, 0.9), (5.0, 1.0), (7.5, 0.85)):
        for sign in (-1.0, 1.0):
            sy = ys + sign * dist * ny
            sx = xs + sign * dist * nx
            c_conf = _bilinear_sample_sparse(clean_confidence, sy, sx)
            L_s = _bilinear_sample_sparse(L, sy, sx)
            luma_w = np.exp(-0.5 * ((L_s - L_cur) / sigma_L) ** 2)
            wt = dir_w * c_conf * luma_w
            a_acc += wt * _bilinear_sample_sparse(a, sy, sx)
            b_acc += wt * _bilinear_sample_sparse(b, sy, sx)
            w_acc += wt

    # 有效采样加权均值；若周边全无干净样本则平滑去饱和至近中性
    has_neighbor = w_acc > 0.05
    a_ref = np.where(has_neighbor, a_acc / np.maximum(w_acc, 1e-6), a_cur * 0.12)
    b_ref = np.where(has_neighbor, b_acc / np.maximum(w_acc, 1e-6), b_cur * 0.12)

    # 紫边/绿边额外平滑去饱和保险（防止邻域残留微弱色散被带回）
    is_purple = purple_mask.ravel()[active_idx] >= green_mask.ravel()[active_idx]
    # 紫色在 Lab 中是 +a, -b；绿色是 -a, +b
    a_ref = np.where(is_purple & (a_ref > 2.0), a_ref * 0.35, a_ref)
    b_ref = np.where(is_purple & (b_ref < -2.0), b_ref * 0.35, b_ref)
    a_ref = np.where((~is_purple) & (a_ref < -2.0), a_ref * 0.35, a_ref)
    b_ref = np.where((~is_purple) & (b_ref > 2.0), b_ref * 0.35, b_ref)

    alpha = np.clip(fringe_mask.ravel()[active_idx] * min(1.0, 0.20 + 0.85 * strength), 0.0, 1.0)
    a_new_vals = a_cur * (1.0 - alpha) + a_ref * alpha
    b_new_vals = b_cur * (1.0 - alpha) + b_ref * alpha

    # 仅替换稀疏掩码像素；非边缘像素严格保留原 uint8 像素（杜绝往返舍入导致的非边缘误改！）
    a_out = a.copy()
    b_out = b.copy()
    a_out.ravel()[active_idx] = a_new_vals
    b_out.ravel()[active_idx] = b_new_vals

    rgb_candidate = lab_to_rgb(np.stack([L, a_out, b_out], axis=-1))
    rgb_clean = rgb_orig.copy()
    # 严格按边缘掩码写入，保证非边缘区域 100.00% 零像素改动！
    write_mask = fringe_mask > 0.02
    rgb_clean[write_mask] = rgb_candidate[write_mask]

    # 5. 端到端量化验收指标（修复前后采用完全一致的 _compute_fringe_scores 口径）
    p_after, g_after = _compute_fringe_scores(rgb_clean)

    p_zone = purple_mask > 0.15
    g_zone = green_mask > 0.15
    purple_red = (
        max(0.0, (float(purple_score[p_zone].sum()) - float(p_after[p_zone].sum())) / max(float(purple_score[p_zone].sum()), 1e-12) * 100.0)
        if np.any(p_zone)
        else 0.0
    )
    green_red = (
        max(0.0, (float(green_score[g_zone].sum()) - float(g_after[g_zone].sum())) / max(float(green_score[g_zone].sum()), 1e-12) * 100.0)
        if np.any(g_zone)
        else 0.0
    )
    t_zone = p_zone | g_zone
    if not np.any(t_zone):
        t_zone = write_mask
    t_before = float(purple_score[t_zone].sum() + green_score[t_zone].sum())
    t_after = float(p_after[t_zone].sum() + g_after[t_zone].sum())
    total_red = max(0.0, (t_before - t_after) / max(t_before, 1e-12) * 100.0) if t_before > 1e-9 else 0.0

    changed_px = np.any(rgb_clean != rgb_orig, axis=-1)
    non_edge_zone = ~edge_band_bool
    non_edge_total = int(np.count_nonzero(non_edge_zone))
    non_edge_changed = int(np.count_nonzero(changed_px & non_edge_zone))
    non_edge_changed_pct = (non_edge_changed / max(non_edge_total, 1)) * 100.0

    L_clean_after = rgb_to_lab(rgb_clean)[..., 0]
    abs_diff = np.abs(rgb_clean.astype(np.int16) - rgb_orig.astype(np.int16))
    metrics = {
        "strength": round(strength, 4),
        "fringe_pixels": int(np.count_nonzero(changed_px)),
        "fringe_area_pct": round(float(np.count_nonzero(changed_px)) / float(h * w) * 100.0, 4),
        "non_edge_changed_pct": round(non_edge_changed_pct, 4),
        "purple_fringe_reduction_pct": round(purple_red, 2),
        "green_fringe_reduction_pct": round(green_red, 2),
        "total_fringe_reduction_pct": round(total_red, 2),
        "luma_hf_corr": round(_compute_luma_hf_corr_from_L(L, L_clean_after), 6),
        "max_abs_diff": int(abs_diff.max()),
        "mean_abs_diff": round(float(abs_diff.mean()), 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if return_debug:
        metrics["_debug"] = {
            "edge_band": edge_band_weight,
            "fringe_mask": fringe_mask,
            "purple_score": purple_score,
            "green_score": green_score,
        }

    return rgb_clean, metrics


# ---------------------------------------------------------------------------
# 核心引擎 3：非振铃微细节放大 (upscale_clean)
# ---------------------------------------------------------------------------
def upscale_clean(
    img: np.ndarray,
    scale: float = 2.0,
    sharpen: float = 0.45,
    halo_limit: float = 1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    非振铃微细节放大引擎：
    - Pillow Lanczos-3 高解析力缩放 + 基于双线性单调凸包络的抗振铃钳位（消灭 Lanczos 负瓣白边）。
    - 仅在 CIE Lab 亮度通道 L* 施加带噪声门控、高光保护与强边界零过冲限幅的微细节反锐化掩码。
    """
    t0 = time.perf_counter()
    rgb_orig = _ensure_rgb_uint8(img)
    h, w = rgb_orig.shape[:2]
    scale = float(scale)
    sharpen = float(np.clip(sharpen, 0.0, 1.5))
    halo_limit = float(max(0.0, halo_limit))

    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be positive and finite, got {scale}")
    if scale > MAX_UPSCALE_FACTOR:
        raise ValueError(f"scale {scale} exceeds MAX_UPSCALE_FACTOR ({MAX_UPSCALE_FACTOR})")

    dst_w = max(1, int(round(w * scale)))
    dst_h = max(1, int(round(h * scale)))
    if dst_w > MAX_IMAGE_DIMENSION or dst_h > MAX_IMAGE_DIMENSION:
        raise ValueError(f"Upscaled dimensions {dst_w}x{dst_h} exceed maximum {MAX_IMAGE_DIMENSION}")
    if dst_w * dst_h > MAX_IMAGE_PIXELS:
        raise ValueError(f"Upscaled pixel count {dst_w * dst_h} exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})")

    if dst_w == w and dst_h == h and sharpen <= 0.0:
        return rgb_orig.copy(), {
            "src_size": [w, h],
            "dst_size": [dst_w, dst_h],
            "scale": round(scale, 4),
            "sharpen": 0.0,
            "halo_overshoot_max": 0.0,
            "halo_pixels_pct": 0.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    pil_src = Image.fromarray(rgb_orig, mode="RGB")
    if dst_w == w and dst_h == h:
        lanczos_u8 = rgb_orig.copy()
        linear_u8 = rgb_orig.copy()
    else:
        lanczos_u8 = np.asarray(pil_src.resize((dst_w, dst_h), Image.Resampling.LANCZOS), dtype=np.uint8)
        linear_u8 = np.asarray(pil_src.resize((dst_w, dst_h), Image.Resampling.BILINEAR), dtype=np.uint8)

    # 1. Anti-Ringing Lanczos：用严格单调零振铃的双线性局部 3x3 包络钳位 Lanczos 负瓣过冲
    lan_f = lanczos_u8.astype(np.float64)
    lin_f = linear_u8.astype(np.float64)
    ar_f = np.empty_like(lan_f)
    for c in range(3):
        c_min = separable_min(lin_f[..., c], 1)
        c_max = separable_max(lin_f[..., c], 1)
        # 在高对比边缘处严格收紧，温和细节处保留 Lanczos 解析度
        edge_span = c_max - c_min
        margin = np.where(edge_span > 35.0, 0.5, 2.5)
        ar_f[..., c] = np.clip(lan_f[..., c], c_min - margin, c_max + margin)
    ar_u8 = np.clip(np.rint(ar_f), 0, 255).astype(np.uint8)

    # 2. 限幅亮度微细节反锐化（零 Halo 白边，不放大色度噪点）
    if sharpen > 0.0:
        lab = rgb_to_lab(ar_u8)
        L = lab[..., 0]
        L_blur = gaussian_blur_2d(L, 1.05)
        detail = L - L_blur

        # 噪声门控 coring：抑制极小压缩噪点被放大
        coring = np.clip((np.abs(detail) - 0.5) / 1.5, 0.0, 1.0)
        # 高光滚降保护：纯白区域绝不过曝炸白边
        hl_guard = np.clip((97.0 - L) / 16.0, 0.10, 1.0)
        # 强边界局部极值限幅（基于双线性无振铃参考亮度包络）
        L_lin = rgb_to_lab(linear_u8)[..., 0]
        L_min_ref = separable_min(L_lin, 1)
        L_max_ref = separable_max(L_lin, 1)
        span_L = L_max_ref - L_min_ref
        # 高反差边缘允许的过冲按反差收敛至接近 0，防 Halo 振铃白边
        edge_damp = np.clip(1.0 - (span_L - 18.0) / 30.0, 0.0, 1.0)
        allowed_over = halo_limit * edge_damp

        L_cand = L + sharpen * detail * coring * hl_guard
        L_clamped = np.clip(L_cand, L_min_ref - allowed_over, L_max_ref + allowed_over)
        L_clamped = np.clip(L_clamped, 0.0, 100.0)
        lab_out = np.stack([L_clamped, lab[..., 1], lab[..., 2]], axis=-1)
        out_u8 = lab_to_rgb(lab_out)
    else:
        out_u8 = ar_u8
        L_lin = rgb_to_lab(linear_u8)[..., 0]
        L_min_ref = separable_min(L_lin, 1)
        L_max_ref = separable_max(L_lin, 1)

    # 3. 量化验收：测量输出相对无振铃双线性包络的最大过冲幅度（检验零 Halo 振铃）
    L_out = rgb_to_lab(out_u8)[..., 0]
    overshoot = np.maximum(0.0, np.maximum(L_out - L_max_ref, L_min_ref - L_out))
    halo_px_pct = float(np.count_nonzero(overshoot > max(2.5, halo_limit + 1.0))) / float(dst_h * dst_w) * 100.0

    return out_u8, {
        "src_size": [w, h],
        "dst_size": [dst_w, dst_h],
        "scale": round(scale, 4),
        "sharpen": round(sharpen, 4),
        "halo_overshoot_max": round(float(overshoot.max()), 3),
        "halo_pixels_pct": round(halo_px_pct, 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# 联合流水线 (clean_image) + 合成极端压力样本生成器
# ---------------------------------------------------------------------------
def clean_image(
    img: np.ndarray,
    moire_strength: float = 0.7,
    defringe_strength: float = 0.7,
    upscale_factor: float = 1.0,
    upscale_sharpen: float = 0.45,
    return_debug: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    完整服装光学修复流水线：
      1) 2D FFT 频域抗摩尔纹 (L* 严格冻结)
      2) 高对比边缘光学去紫边/绿边 (非边缘 0 改动)
      3) 可选非振铃微细节放大 (scale > 1.0)
    """
    t0 = time.perf_counter()
    rgb_orig = _ensure_rgb_uint8(img)
    cur = rgb_orig

    cur, m_moire = remove_moire(cur, strength=moire_strength, return_debug=return_debug)
    cur, m_defringe = remove_fringing(cur, strength=defringe_strength, return_debug=return_debug)

    luma_hf_corr_total = compute_luma_hf_corr(rgb_orig, cur)
    abs_diff = np.abs(cur.astype(np.int16) - rgb_orig.astype(np.int16))

    m_upscale: dict[str, Any] | None = None
    final_img = cur
    if upscale_factor > 1.0 + 1e-6:
        final_img, m_upscale = upscale_clean(cur, scale=upscale_factor, sharpen=upscale_sharpen)

    report: dict[str, Any] = {
        "input_size": [int(rgb_orig.shape[1]), int(rgb_orig.shape[0])],
        "output_size": [int(final_img.shape[1]), int(final_img.shape[0])],
        "moire": {k: v for k, v in m_moire.items() if k != "_debug"},
        "defringe": {k: v for k, v in m_defringe.items() if k != "_debug"},
        "upscale": m_upscale,
        "overall": {
            "luma_hf_corr": round(luma_hf_corr_total, 6),
            "max_abs_diff": int(abs_diff.max()),
            "mean_abs_diff": round(float(abs_diff.mean()), 4),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
    if return_debug:
        report["_debug"] = {
            "moire": m_moire.get("_debug", {}),
            "defringe": m_defringe.get("_debug", {}),
            "pre_upscale": cur,
        }
    return final_img, report


def generate_stress_sample(width: int = 640, height: int = 640) -> tuple[np.ndarray, dict[str, Any]]:
    """
    构造极端服装商拍合成压力测试图（确定性可复现，无外部依赖）：
      - 浅暖白棚拍背景 (RGB 242, 240, 236)
      - 居中精细条纹/斜纹针织衬衫面板（高频周期纱线纹理 + 强彩虹伪色摩尔纹干涉波）
      - 白色领口/袖口高对比边缘（人为注入 2~3 px 强烈光学紫边 + 强烈光学绿边）
      - 右下角纯紫色织物色卡对照块（验证去紫边引擎绝不误伤紫色衣物主体！）
    返回 (rgb_u8, ground_truth_meta)。
    """
    width = int(width)
    height = int(height)
    if width < 16 or height < 16:
        raise ValueError(f"Stress sample dimensions must be >= 16x16, got {width}x{height}")
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValueError(f"Stress sample dimensions {width}x{height} exceed maximum {MAX_IMAGE_DIMENSION}")
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(f"Stress sample pixel count {width * height} exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})")
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)

    # 1. 浅暖白棚拍背景
    base = np.zeros((height, width, 3), dtype=np.float64)
    base[..., 0] = 242.0 - 6.0 * (yy / height)
    base[..., 1] = 240.0 - 6.0 * (yy / height)
    base[..., 2] = 236.0 - 5.0 * (yy / height)

    # 2. 衬衫主布料区（高频细条纹 + 交叉针织纱线亮度纹理，本色为中性浅冷灰蓝）
    x0, x1 = int(width * 0.14), int(width * 0.86)
    y0, y1 = int(height * 0.14), int(height * 0.86)
    garment_mask = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)

    # 精细斜纹+竖条纹纱线亮度调制（周期 4px 与 5px，测试 L* 高频纹理 100% 保留）
    yarn = (
        18.0 * np.sin(2.0 * math.pi * xx / 4.0)
        + 10.0 * np.sin(2.0 * math.pi * (xx * 0.7 + yy * 0.7) / 5.0)
        + 6.0 * np.sin(2.0 * math.pi * yy / 6.0)
    )
    # 柔和衣褶立体明暗
    fold = 16.0 * np.sin(2.0 * math.pi * (xx - x0) / max(1.0, (x1 - x0) * 0.55))
    garment_L = np.clip(118.0 + fold + yarn, 40.0, 215.0)

    for c, tint in enumerate((-6.0, 2.0, 10.0)):
        base[..., c] = np.where(garment_mask, np.clip(garment_L + tint, 0.0, 255.0), base[..., c])

    # 3. 顶部白色衬衫翻领（高对比度纯白区域）
    collar_x0, collar_x1 = int(width * 0.30), int(width * 0.70)
    collar_y0, collar_y1 = int(height * 0.14), int(height * 0.31)
    collar_mask = (xx >= collar_x0) & (xx < collar_x1) & (yy >= collar_y0) & (yy < collar_y1)
    base[collar_mask] = np.array([246.0, 246.0, 244.0])

    # 4. 右下角纯紫色织物对照块（测试去紫边绝不误伤紫色衣服主体！）
    pv_x0, pv_x1 = int(width * 0.62), int(width * 0.82)
    pv_y0, pv_y1 = int(height * 0.64), int(height * 0.82)
    purple_cloth_mask = (xx >= pv_x0) & (xx < pv_x1) & (yy >= pv_y0) & (yy < pv_y1)
    pv_tex = 5.0 * np.sin(2.0 * math.pi * xx / 5.0)
    base[..., 0] = np.where(purple_cloth_mask, np.clip(145.0 + pv_tex, 0, 255), base[..., 0])
    base[..., 1] = np.where(purple_cloth_mask, np.clip(62.0 + pv_tex, 0, 255), base[..., 1])
    base[..., 2] = np.where(purple_cloth_mask, np.clip(178.0 + pv_tex, 0, 255), base[..., 2])

    clean_ref = np.clip(np.rint(base), 0, 255).astype(np.uint8)

    # 5. 在针织衣身区域注入强彩虹伪色摩尔纹（在 Lab 的 a*, b* 注入双频周期波，严格不动 L*）
    moire_region = garment_mask & (~collar_mask) & (~purple_cloth_mask)
    lab_dirty = rgb_to_lab(clean_ref)
    # 两组典型斜向 + 水平彩虹拍频摩尔纹（周期 ~14px 与 ~22px）
    wave_a = (
        22.0 * np.sin(2.0 * math.pi * (0.068 * xx + 0.024 * yy))
        + 15.0 * np.cos(2.0 * math.pi * (0.018 * xx - 0.048 * yy))
    )
    wave_b = (
        22.0 * np.cos(2.0 * math.pi * (0.068 * xx + 0.024 * yy))
        - 15.0 * np.sin(2.0 * math.pi * (0.018 * xx - 0.048 * yy))
    )
    lab_dirty[..., 1] = np.where(moire_region, lab_dirty[..., 1] + wave_a, lab_dirty[..., 1])
    lab_dirty[..., 2] = np.where(moire_region, lab_dirty[..., 2] + wave_b, lab_dirty[..., 2])
    dirty = lab_to_rgb(lab_dirty).astype(np.float64)

    # 6. 在高对比白领下/左缘与衣身左边界注入 2~3 px 强烈光学紫边；在衣身右/下高对比边缘注入 2~3 px 强烈光学绿边
    # 紫边带：白领下边沿 + 衣身左外边沿
    p_band_1 = (xx >= collar_x0) & (xx < collar_x1) & (yy >= collar_y1 - 1) & (yy <= collar_y1 + 1)
    p_band_2 = (yy >= y0) & (yy < y1) & (xx >= x0 - 2) & (xx <= x0)
    purple_fringe_mask = p_band_1 | p_band_2
    dirty[..., 0] = np.where(purple_fringe_mask, np.clip(dirty[..., 0] + 68.0, 0, 255), dirty[..., 0])
    dirty[..., 1] = np.where(purple_fringe_mask, np.clip(dirty[..., 1] - 78.0, 0, 255), dirty[..., 1])
    dirty[..., 2] = np.where(purple_fringe_mask, np.clip(dirty[..., 2] + 85.0, 0, 255), dirty[..., 2])

    # 绿边带：白领右边沿 + 衣身右外边沿
    g_band_1 = (yy >= collar_y0) & (yy < collar_y1) & (xx >= collar_x1 - 1) & (xx <= collar_x1 + 1)
    g_band_2 = (yy >= y0) & (yy < y1) & (xx >= x1 - 1) & (xx <= x1 + 1)
    green_fringe_mask = g_band_1 | g_band_2
    dirty[..., 0] = np.where(green_fringe_mask, np.clip(dirty[..., 0] - 68.0, 0, 255), dirty[..., 0])
    dirty[..., 1] = np.where(green_fringe_mask, np.clip(dirty[..., 1] + 82.0, 0, 255), dirty[..., 1])
    dirty[..., 2] = np.where(green_fringe_mask, np.clip(dirty[..., 2] - 68.0, 0, 255), dirty[..., 2])

    dirty_u8 = np.clip(np.rint(dirty), 0, 255).astype(np.uint8)
    meta = {
        "clean_ref": clean_ref,
        "moire_region": moire_region,
        "purple_fringe_mask": purple_fringe_mask,
        "green_fringe_mask": green_fringe_mask,
        "purple_cloth_mask": purple_cloth_mask,
        "purple_cloth_interior": (xx >= pv_x0 + 6) & (xx < pv_x1 - 6) & (yy >= pv_y0 + 6) & (yy < pv_y1 - 6),
    }
    return dirty_u8, meta


# ---------------------------------------------------------------------------
# 脱敏、哈希、可视化渲染与深蓝灰 300% 放大 HTML 报告
# ---------------------------------------------------------------------------
_ABS_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:[\\/][^\s\"'<>|]+"),
    re.compile(r"\\\\[^\s\"'<>|]+"),
    re.compile(r"/(?:Users|home|var|etc|opt|mnt)/[^\s\"'<>|]+"),
]


_PREFIX_DIR_PATTERN = re.compile(
    r"^(?:[A-Za-z]:[\\/]|\\\\[^\\/]+[\\/]|/(?:Users|home|var|etc|opt|mnt|tmp)/)(?:[^\\/<>]+?[\\/])*",
    re.IGNORECASE,
)


def sanitize_message(raw: str) -> str:
    """保留诊断文本语义，同时将异常/报错中的本地绝对路径脱敏。"""
    text = str(raw)
    for pat in _ABS_PATH_PATTERNS:
        text = pat.sub("[redacted_path]", text)
    return text


def sanitize_label(raw: str) -> str:
    """将任意路径或用户输入脱敏为安全纯展示标签（绝不泄露绝对盘符路径或用户名）。"""
    text = str(raw).strip()
    if not text:
        return "sample"
    # 剥离前置绝对/UNC 盘符与目录段，同时保留文件名主体（不误切标签内的 '</script>'）
    cleaned = _PREFIX_DIR_PATTERN.sub("", text)
    # 若仍有不含 HTML 标签的普通相对目录分隔符，取最后一段基名
    if "<" not in cleaned and ">" not in cleaned:
        cleaned = cleaned.replace("\\", "/").rsplit("/", 1)[-1]
    elif "\\" in cleaned:
        cleaned = cleaned.rsplit("\\", 1)[-1]
    for pat in _ABS_PATH_PATTERNS:
        cleaned = pat.sub("[redacted]", cleaned)
    return cleaned or "sample"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _img_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _colormap_slate_plasma(norm_2d: np.ndarray) -> np.ndarray:
    """
    深蓝灰实验室科学配色映射（0.0 对应 #0f172a 深蓝灰，严格不含 #000000 纯黑！）：
      0.00 -> (15, 23, 42)   #0f172a 深蓝灰
      0.30 -> (30, 58, 138)  #1e3a8a 钴蓝
      0.58 -> (56, 189, 248) #38bdf8 冰青
      0.82 -> (251, 191, 36) #fbbf24 琥珀金
      1.00 -> (251, 113, 133)#fb7185 玫瑰粉
    """
    v = np.clip(np.asarray(norm_2d, dtype=np.float64), 0.0, 1.0)
    stops = np.array([0.0, 0.30, 0.58, 0.82, 1.0], dtype=np.float64)
    colors = np.array(
        [
            [15.0, 23.0, 42.0],
            [30.0, 58.0, 138.0],
            [56.0, 189.0, 248.0],
            [251.0, 191.0, 36.0],
            [251.0, 113.0, 133.0],
        ],
        dtype=np.float64,
    )
    out = np.empty(v.shape + (3,), dtype=np.uint8)
    for c in range(3):
        out[..., c] = np.clip(np.rint(np.interp(v, stops, colors[:, c])), 15, 255).astype(np.uint8)
    return out


def _select_best_roi(rgb_before: np.ndarray, rgb_after: np.ndarray, crop_size: int = 160) -> tuple[int, int, int, int]:
    """自动锁定全图中修复变化最显著（摩尔纹/紫边最集中）的局部裁切区域；干净样本则聚焦主体高对比织物区。"""
    h, w = rgb_before.shape[:2]
    cw = min(crop_size, w)
    ch = min(crop_size, h)
    diff = np.abs(rgb_after.astype(np.float64) - rgb_before.astype(np.float64)).mean(axis=-1)
    significant_change = float(np.percentile(diff, 99.5)) >= 2.5

    if not significant_change:
        # 干净真实样本聚焦于主体区域（避开四周背景挂杆）的高对比衣领/针织纹理处
        L = rgb_to_lab(rgb_before)[..., 0]
        _, _, g = sobel_grad(L)
        energy = box_mean(g, max(4, min(cw, ch) // 6))
        y_lo = max(ch // 2, int(h * 0.20))
        y_hi = min(h - (ch - ch // 2), max(y_lo + 1, int(h * 0.80)))
        x_lo = max(cw // 2, int(w * 0.20))
        x_hi = min(w - (cw - cw // 2), max(x_lo + 1, int(w * 0.80)))
    else:
        energy = box_mean(diff, max(4, min(cw, ch) // 4))
        y_lo, y_hi = ch // 2, max(ch // 2 + 1, h - (ch - ch // 2))
        x_lo, x_hi = cw // 2, max(cw // 2 + 1, w - (cw - cw // 2))

    sub = energy[y_lo:y_hi, x_lo:x_hi]
    if sub.size == 0:
        return 0, 0, cw, ch
    idx = int(np.argmax(sub))
    sy, sx = divmod(idx, sub.shape[1])
    cy, cx = y_lo + sy, x_lo + sx
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return x0, y0, x0 + cw, y0 + ch


def _render_spectrum_png(spec_2d: np.ndarray, size: int = 240) -> Image.Image:
    s = np.asarray(spec_2d, dtype=np.float64)
    if s.size == 0 or float(s.max()) <= 1e-9:
        rgb = np.full((size, size, 3), (15, 23, 42), dtype=np.uint8)
        return Image.fromarray(rgb, mode="RGB")
    lo = float(np.percentile(s, 5))
    hi = float(np.percentile(s, 99.7))
    norm = np.clip((s - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    rgb = _colormap_slate_plasma(norm)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.BILINEAR)


def _render_mask_png(mask_2d: np.ndarray, size: int = 240) -> Image.Image:
    m = np.clip(np.asarray(mask_2d, dtype=np.float64), 0.0, 1.0)
    if m.size == 0:
        rgb = np.full((size, size, 3), (15, 23, 42), dtype=np.uint8)
        return Image.fromarray(rgb, mode="RGB")
    rgb = _colormap_slate_plasma(m)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.BILINEAR)


def build_compare_sheet(
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    debug_info: dict[str, Any],
    label: str,
    crop_size: int = 160,
) -> Image.Image:
    """生成深蓝灰实验室 300% 放大与频谱对比拼图 (--sheet)。"""
    x0, y0, x1, y1 = _select_best_roi(rgb_before, rgb_after, crop_size=crop_size)
    crop_b = Image.fromarray(rgb_before[y0:y1, x0:x1], mode="RGB")
    crop_a = Image.fromarray(rgb_after[y0:y1, x0:x1], mode="RGB")

    # 300% 像素级放大（NEAREST 保持真实像素颗粒与边缘清晰可读）
    zoom_w, zoom_h = 360, 360
    z_b = crop_b.resize((zoom_w, zoom_h), Image.Resampling.NEAREST)
    z_a = crop_a.resize((zoom_w, zoom_h), Image.Resampling.NEAREST)

    # 差异 8x 增益热力图
    diff_crop = np.abs(rgb_after[y0:y1, x0:x1].astype(np.float64) - rgb_before[y0:y1, x0:x1].astype(np.float64)).mean(axis=-1)
    diff_rgb = _colormap_slate_plasma(np.clip(diff_crop / 28.0, 0.0, 1.0))
    z_diff = Image.fromarray(diff_rgb, mode="RGB").resize((zoom_w, zoom_h), Image.Resampling.NEAREST)

    # 频谱三联图
    m_dbg = debug_info.get("moire", {})
    sp_b = _render_spectrum_png(m_dbg.get("spectrum_before", np.zeros((16, 16))), size=220)
    sp_m = _render_mask_png(m_dbg.get("notch_mask", np.zeros((16, 16))), size=220)
    sp_a = _render_spectrum_png(m_dbg.get("spectrum_after", np.zeros((16, 16))), size=220)

    pad = 24
    header_h = 56
    row1_y = header_h + 26
    row2_y = row1_y + zoom_h + 44
    canvas_w = pad * 4 + zoom_w * 3
    canvas_h = row2_y + 220 + pad + 18

    # 深蓝灰背景 #0f172a（绝不使用纯黑）
    sheet = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    # 顶栏卡片 #162033
    draw.rectangle([0, 0, canvas_w, header_h], fill=(22, 32, 51))
    draw.text((pad, 18), f"OPTICAL CLEAN LAB SHEET | {sanitize_label(label)} | ROI ({x0},{y0})-({x1},{y1}) @ 300%", fill=(241, 245, 249), font=font)

    # Row 1: 300% Before / After / Diff
    titles1 = ["BEFORE (300% ZOOM)", "AFTER (300% ZOOM)", "DELTA HEATMAP (8x GAIN)"]
    imgs1 = [z_b, z_a, z_diff]
    for i, (t, im) in enumerate(zip(titles1, imgs1)):
        px = pad + i * (zoom_w + pad)
        draw.text((px, row1_y - 18), t, fill=(148, 163, 184), font=font)
        sheet.paste(im, (px, row1_y))
        draw.rectangle([px - 1, row1_y - 1, px + zoom_w, row1_y + zoom_h], outline=(51, 65, 85), width=1)

    # Row 2: FFT Spectrum Before / Notch Mask / Spectrum After
    titles2 = ["2D FFT CHROMA SPECTRUM (BEFORE)", "ADAPTIVE GAUSSIAN NOTCH MASK", "2D FFT CHROMA SPECTRUM (AFTER)"]
    imgs2 = [sp_b, sp_m, sp_a]
    for i, (t, im) in enumerate(zip(titles2, imgs2)):
        px = pad + i * (zoom_w + pad) + (zoom_w - 220) // 2
        draw.text((px, row2_y - 18), t, fill=(56, 189, 248), font=font)
        sheet.paste(im, (px, row2_y))
        draw.rectangle([px - 1, row2_y - 1, px + 220, row2_y + 220], outline=(51, 65, 85), width=1)

    return sheet


def render_html_report(entries: list[dict[str, Any]], title: str = "服装商拍 2D 频域抗摩尔纹与光学去紫边实验室报告") -> str:
    """
    生成自包含深蓝灰精修主题 300% 局部放大前后对比 HTML 报告。
    红线保证：
      - 严格深蓝灰主题 (#0f172a / #162033)，零 #000000 / #000 / rgb(0,0,0) 纯黑底
      - 零外网 CDN / 零 http(s) 外链
      - 零 setInterval
      - 完整 html.escape XSS 转义
      - 绝对路径全面脱敏
    """
    has_abs_in_title = (":\\" in title or ":/" in title) or any(p.search(title) for p in _ABS_PATH_PATTERNS)
    safe_title = html.escape(sanitize_label(title) if has_abs_in_title else title, quote=True)

    n = max(1, len(entries))
    avg_luma = sum(float(e["metrics"]["overall"]["luma_hf_corr"]) for e in entries) / n
    avg_moire = sum(float(e["metrics"]["moire"]["moire_energy_reduction_pct"]) for e in entries) / n
    avg_fringe = sum(float(e["metrics"]["defringe"]["total_fringe_reduction_pct"]) for e in entries) / n
    max_non_edge = max((float(e["metrics"]["defringe"]["non_edge_changed_pct"]) for e in entries), default=0.0)
    total_ms = sum(float(e["metrics"]["overall"]["elapsed_ms"]) for e in entries)

    cards_html: list[str] = []
    for idx, entry in enumerate(entries):
        label = html.escape(sanitize_label(entry["label"]), quote=True)
        m = entry["metrics"]
        mm = m["moire"]
        mf = m["defringe"]
        mo = m["overall"]
        mu = m.get("upscale")
        roi = [int(r) for r in entry["roi"]]
        sha_short = html.escape(str(entry.get("output_sha256", ""))[:16], quote=True)
        uri_zoom_after = html.escape(str(entry["uri_zoom_after"]), quote=True)
        uri_zoom_before = html.escape(str(entry["uri_zoom_before"]), quote=True)
        uri_full_after = html.escape(str(entry["uri_full_after"]), quote=True)
        uri_diff_zoom = html.escape(str(entry["uri_diff_zoom"]), quote=True)
        uri_spec_before = html.escape(str(entry["uri_spec_before"]), quote=True)
        uri_notch_mask = html.escape(str(entry["uri_notch_mask"]), quote=True)
        uri_spec_after = html.escape(str(entry["uri_spec_after"]), quote=True)
        uri_fringe_mask = html.escape(str(entry["uri_fringe_mask"]), quote=True)

        luma_ok = float(mo["luma_hf_corr"]) >= 0.99
        edge_ok = float(mf["non_edge_changed_pct"]) < 1.0
        badge_luma = '<span class="badge ok">L* 高频锁定 PASS</span>' if luma_ok else '<span class="badge warn">L* 复检</span>'
        badge_edge = '<span class="badge ok">非边缘零误伤 PASS</span>' if edge_ok else '<span class="badge warn">非边缘复检</span>'

        upscale_row = ""
        if mu is not None:
            upscale_row = (
                f"<tr><td>非振铃放大 (upscale_clean)</td>"
                f"<td>{html.escape(str(mu['src_size'][0]))}×{html.escape(str(mu['src_size'][1]))} → "
                f"{html.escape(str(mu['dst_size'][0]))}×{html.escape(str(mu['dst_size'][1]))} "
                f"(max overshoot {html.escape(str(mu['halo_overshoot_max']))} L*, Halo {html.escape(str(mu['halo_pixels_pct']))}%)</td></tr>"
            )

        card = f"""
        <section class="sample-card" data-idx="{idx}">
          <div class="card-head">
            <div>
              <h2 class="sample-title">{label}</h2>
              <p class="sample-sub">
                分辨率 {html.escape(str(m['input_size'][0]))}×{html.escape(str(m['input_size'][1]))}
                · 自动锁定 300% ROI ({roi[0]}, {roi[1]})–({roi[2]}, {roi[3]})
                · 耗时 {html.escape(str(mo['elapsed_ms']))} ms
                · 输出 SHA-256 <code>{sha_short}…</code>
              </p>
            </div>
            <div class="badges">{badge_luma}{badge_edge}</div>
          </div>

          <div class="inspector-grid">
            <div class="panel">
              <div class="panel-label">交互式 300% 局部放大对比（拖动滑块左右扫视前后差异）</div>
              <div class="compare-stage" id="stage-{idx}">
                <img class="pixel-img base-img" src="{uri_zoom_after}" alt="After 300%">
                <div class="before-clip" id="clip-{idx}">
                  <img class="pixel-img top-img" src="{uri_zoom_before}" alt="Before 300%">
                </div>
                <div class="split-line" id="line-{idx}"></div>
                <span class="tag tag-left">原图 BEFORE 300%</span>
                <span class="tag tag-right">修复 AFTER 300%</span>
              </div>
              <div class="slider-bar">
                <span>原图</span>
                <input type="range" min="0" max="100" value="50" class="cmp-range" data-target="{idx}" aria-label="Before and After split slider">
                <span>修复后</span>
              </div>
            </div>

            <div class="panel">
              <div class="panel-label">全景缩略与差异/紫边掩码定位</div>
              <div class="mini-grid-2">
                <figure>
                  <img src="{uri_full_after}" alt="Full cleaned preview" class="contain-img">
                  <figcaption>修复后全景预览（含 ROI 蓝框定位）</figcaption>
                </figure>
                <figure>
                  <img src="{uri_diff_zoom}" alt="Delta heatmap" class="pixel-img">
                  <figcaption>300% 局部修复差异热力图（8× 增益）</figcaption>
                </figure>
              </div>
            </div>
          </div>

          <div class="fft-strip">
            <figure class="fft-box">
              <img src="{uri_spec_before}" alt="FFT Before">
              <figcaption>修复前 2D FFT 联合色度频谱</figcaption>
            </figure>
            <figure class="fft-box">
              <img src="{uri_notch_mask}" alt="Notch Mask">
              <figcaption>自适应平滑高斯陷波衰减掩码</figcaption>
            </figure>
            <figure class="fft-box">
              <img src="{uri_spec_after}" alt="FFT After">
              <figcaption>修复后 2D FFT 联合色度频谱</figcaption>
            </figure>
            <figure class="fft-box">
              <img src="{uri_fringe_mask}" alt="Fringe Mask">
              <figcaption>高对比边缘紫/绿边检测掩码</figcaption>
            </figure>
          </div>

          <div class="metrics-wrap">
            <table class="metrics-table">
              <thead><tr><th>光学指标项</th><th>实测值</th></tr></thead>
              <tbody>
                <tr><td>亮度高频纹理保留相关系数 (<code>luma_hf_corr</code>)</td><td><strong>{html.escape(str(mo['luma_hf_corr']))}</strong> (阈值 ≥ 0.99)</td></tr>
                <tr><td>2D FFT 摩尔纹尖峰能量降幅 (<code>moire_energy_reduction_pct</code>)</td><td><strong>{html.escape(str(mm['moire_energy_reduction_pct']))}%</strong> (检出尖峰 {html.escape(str(mm['detected_peak_count']))} 个, strength={html.escape(str(mm['strength']))})</td></tr>
                <tr><td>全中高频色度能量降幅 (<code>chroma_hf_energy_reduction_pct</code>)</td><td>{html.escape(str(mm['chroma_hf_energy_reduction_pct']))}%</td></tr>
                <tr><td>光学去紫边 / 绿边降幅 (<code>purple / green / total</code>)</td><td><strong>{html.escape(str(mf['purple_fringe_reduction_pct']))}%</strong> / <strong>{html.escape(str(mf['green_fringe_reduction_pct']))}%</strong> / <strong>{html.escape(str(mf['total_fringe_reduction_pct']))}%</strong> (修正 {html.escape(str(mf['fringe_pixels']))} px)</td></tr>
                <tr><td>非边缘主体区域改动率 (<code>non_edge_changed_pct</code>)</td><td><strong>{html.escape(str(mf['non_edge_changed_pct']))}%</strong> (阈值 &lt; 1.0%)</td></tr>
                <tr><td>全图像素误差 (<code>max_abs_diff / mean_abs_diff</code>)</td><td>{html.escape(str(mo['max_abs_diff']))} / {html.escape(str(mo['mean_abs_diff']))}</td></tr>
                {upscale_row}
              </tbody>
            </table>
          </div>
        </section>
        """
        cards_html.append(card)

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #0f172a;
    --surface: #162033;
    --surface-2: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --rose: #fb7185;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 20px 56px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1240px; margin: 0 auto; }}
  header.hero {{
    background: linear-gradient(135deg, #162033 0%, #1e293b 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 22px;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.55);
  }}
  .hero h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 700; letter-spacing: 0.2px; }}
  .hero p {{ margin: 0; color: var(--muted); font-size: 13.5px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin-top: 18px;
  }}
  .kpi {{
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted); }}
  .kpi-val {{ font-size: 20px; font-weight: 700; color: var(--accent); margin-top: 2px; }}
  .kpi-val.ok {{ color: var(--ok); }}
  .sample-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 22px;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.45);
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    flex-wrap: wrap;
    border-bottom: 1px solid var(--border);
    padding-bottom: 14px;
    margin-bottom: 18px;
  }}
  .sample-title {{ margin: 0; font-size: 18px; }}
  .sample-sub {{ margin: 4px 0 0; font-size: 12.5px; color: var(--muted); }}
  .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .badge {{
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
  }}
  .badge.ok {{ background: rgba(52, 211, 153, 0.14); color: var(--ok); border-color: rgba(52, 211, 153, 0.45); }}
  .badge.warn {{ background: rgba(251, 191, 36, 0.14); color: var(--warn); border-color: rgba(251, 191, 36, 0.45); }}
  .inspector-grid {{
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    gap: 18px;
    margin-bottom: 18px;
  }}
  @media (max-width: 900px) {{
    .inspector-grid {{ grid-template-columns: 1fr; }}
  }}
  .panel {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
  }}
  .panel-label {{ font-size: 12.5px; color: var(--accent); font-weight: 600; margin-bottom: 10px; }}
  .compare-stage {{
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    max-height: 440px;
    overflow: hidden;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    user-select: none;
  }}
  .compare-stage img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .pixel-img {{ image-rendering: pixelated; }}
  .before-clip {{
    position: absolute;
    inset: 0;
    clip-path: inset(0 50% 0 0);
  }}
  .split-line {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    background: var(--accent);
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.75);
    pointer-events: none;
  }}
  .tag {{
    position: absolute;
    top: 10px;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.82);
    border: 1px solid var(--border);
    color: var(--text);
  }}
  .tag-left {{ left: 10px; }}
  .tag-right {{ right: 10px; }}
  .slider-bar {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 10px;
    font-size: 12px;
    color: var(--muted);
  }}
  .cmp-range {{ flex: 1; accent-color: #38bdf8; cursor: ew-resize; }}
  .mini-grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }}
  figure {{ margin: 0; }}
  figure img {{
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: contain;
    background: var(--surface-2);
    border-radius: 8px;
    border: 1px solid var(--border);
    display: block;
  }}
  figcaption {{ font-size: 11.5px; color: var(--muted); margin-top: 6px; text-align: center; }}
  .fft-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 18px;
  }}
  @media (max-width: 820px) {{
    .fft-strip {{ grid-template-columns: repeat(2, 1fr); }}
  }}
  .fft-box {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px;
  }}
  .metrics-wrap {{ overflow-x: auto; }}
  .metrics-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  .metrics-table th, .metrics-table td {{
    padding: 9px 12px;
    border-bottom: 1px solid var(--border);
    text-align: left;
  }}
  .metrics-table th {{ color: var(--muted); font-weight: 600; background: var(--bg); }}
  .metrics-table code {{
    background: var(--surface-2);
    color: var(--accent);
    padding: 1px 6px;
    border-radius: 4px;
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 12px;
  }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 24px; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1>{safe_title}</h1>
    <p>纯 Python 3.12 + NumPy + Pillow 频域抗摩尔纹（CIE Lab L* 严冻 + 2D FFT 自适应高斯陷波）与高对比边缘光学去紫/绿边实验室 · 版本 v{VERSION}</p>
    <div class="kpi-row">
      <div class="kpi"><div class="kpi-label">验收样本数</div><div class="kpi-val">{len(entries)}</div></div>
      <div class="kpi"><div class="kpi-label">平均 L* 高频保留相关</div><div class="kpi-val ok">{avg_luma:.4f}</div></div>
      <div class="kpi"><div class="kpi-label">平均摩尔纹峰能量降幅</div><div class="kpi-val">{avg_moire:.1f}%</div></div>
      <div class="kpi"><div class="kpi-label">平均色散边缘降幅</div><div class="kpi-val">{avg_fringe:.1f}%</div></div>
      <div class="kpi"><div class="kpi-label">非边缘最大改动率</div><div class="kpi-val ok">{max_non_edge:.3f}%</div></div>
      <div class="kpi"><div class="kpi-label">总计算耗时</div><div class="kpi-val">{total_ms:.1f} ms</div></div>
    </div>
  </header>
  {"".join(cards_html)}
  <footer>Optical Clean Lab v{VERSION} · Offline Self-Contained Report · Zero External CDN · Zero Pure Black</footer>
</div>
<script>
(function() {{
  var sliders = document.querySelectorAll('.cmp-range');
  for (var i = 0; i < sliders.length; i++) {{
    sliders[i].addEventListener('input', function(ev) {{
      var idx = ev.target.getAttribute('data-target');
      var pct = Number(ev.target.value);
      var clip = document.getElementById('clip-' + idx);
      var line = document.getElementById('line-' + idx);
      if (clip) clip.style.clipPath = 'inset(0 ' + (100 - pct) + '% 0 0)';
      if (line) line.style.left = pct + '%';
    }});
  }}
}})();
</script>
</body>
</html>
"""
    return doc


def _prepare_html_entry(
    label: str,
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    report: dict[str, Any],
    output_sha256: str,
    crop_size: int = 160,
) -> dict[str, Any]:
    dbg = report.get("_debug", {})
    pre_up = dbg.get("pre_upscale", rgb_after)
    x0, y0, x1, y1 = _select_best_roi(rgb_before, pre_up, crop_size=crop_size)

    zoom_b = Image.fromarray(rgb_before[y0:y1, x0:x1], mode="RGB").resize((360, 360), Image.Resampling.NEAREST)
    zoom_a = Image.fromarray(pre_up[y0:y1, x0:x1], mode="RGB").resize((360, 360), Image.Resampling.NEAREST)

    diff_crop = np.abs(pre_up[y0:y1, x0:x1].astype(np.float64) - rgb_before[y0:y1, x0:x1].astype(np.float64)).mean(axis=-1)
    diff_img = Image.fromarray(_colormap_slate_plasma(np.clip(diff_crop / 28.0, 0.0, 1.0)), mode="RGB").resize((360, 360), Image.Resampling.NEAREST)

    # 全景图上标出 300% ROI 冰青色方框
    full_im = Image.fromarray(pre_up, mode="RGB")
    h, w = pre_up.shape[:2]
    max_side = 420
    ratio = min(1.0, max_side / float(max(h, w)))
    tw, th = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
    full_thumb = full_im.resize((tw, th), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(full_thumb)
    rx0, ry0 = int(round(x0 * ratio)), int(round(y0 * ratio))
    rx1, ry1 = int(round(x1 * ratio)), int(round(y1 * ratio))
    draw.rectangle([rx0, ry0, rx1, ry1], outline=(56, 189, 248), width=2)

    m_dbg = dbg.get("moire", {})
    f_dbg = dbg.get("defringe", {})
    sp_b = _render_spectrum_png(m_dbg.get("spectrum_before", np.zeros((16, 16))), size=220)
    sp_m = _render_mask_png(m_dbg.get("notch_mask", np.zeros((16, 16))), size=220)
    sp_a = _render_spectrum_png(m_dbg.get("spectrum_after", np.zeros((16, 16))), size=220)
    fr_m = _render_mask_png(f_dbg.get("fringe_mask", np.zeros((16, 16))), size=220)

    clean_metrics = {k: v for k, v in report.items() if k != "_debug"}
    return {
        "label": sanitize_label(label),
        "roi": [x0, y0, x1, y1],
        "output_sha256": output_sha256,
        "metrics": clean_metrics,
        "uri_zoom_before": _img_to_data_uri(zoom_b),
        "uri_zoom_after": _img_to_data_uri(zoom_a),
        "uri_diff_zoom": _img_to_data_uri(diff_img),
        "uri_full_after": _img_to_data_uri(full_thumb),
        "uri_spec_before": _img_to_data_uri(sp_b),
        "uri_notch_mask": _img_to_data_uri(sp_m),
        "uri_spec_after": _img_to_data_uri(sp_a),
        "uri_fringe_mask": _img_to_data_uri(fr_m),
    }


# ---------------------------------------------------------------------------
# CLI 入口（防原地覆写 Exit 2）
# ---------------------------------------------------------------------------
def is_reparse_or_symlink(path: Path) -> bool:
    """检测路径自身是否为符号链接或 Windows NTFS 重解析点（Junction / Symlink）。"""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs and (attrs & FILE_ATTRIBUTE_REPARSE_POINT))


def _trusted_system_ancestors() -> set[str]:
    anchors: set[str] = set()
    for base in (Path.cwd(), Path(tempfile.gettempdir()), Path(__file__).parent):
        for norm in (os.path.abspath(str(base)), os.path.realpath(str(base))):
            abs_base = Path(norm)
            for anc in (abs_base, *abs_base.parents):
                anchors.add(os.path.normcase(str(anc)))
    return anchors


def has_unsafe_reparse_path(path: Path) -> bool:
    """检测目标路径或其非系统父目录链中是否存在符号链接或 NTFS Junction 重解析点。"""
    abs_p = Path(os.path.abspath(str(path)))
    if os.path.lexists(abs_p) and is_reparse_or_symlink(abs_p):
        return True
    trusted = _trusted_system_ancestors()
    for anc in abs_p.parents:
        key = os.path.normcase(str(anc))
        if key in trusted:
            break
        if os.path.lexists(anc) and is_reparse_or_symlink(anc):
            return True
    return False


def _is_same_path(a: Path, b: Path) -> bool:
    try:
        if os.path.lexists(a) and os.path.lexists(b) and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    try:
        if os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b))):
            return True
    except OSError:
        pass
    try:
        if a.resolve() == b.resolve():
            return True
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def _safe_load_rgb_file(src: Path) -> np.ndarray:
    """安全加载单张图像：阻断软链接/重解析点、超大文件、DecompressionBomb 与 16-bit 截断过曝。"""
    if has_unsafe_reparse_path(src):
        raise ValueError(f"Refusing to read symlink or NTFS reparse point: {sanitize_label(src.name)}")
    st = os.lstat(src)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Input is not a regular file: {sanitize_label(src.name)}")
    if st.st_size <= 0:
        raise ValueError(f"Image file is empty: {sanitize_label(src.name)}")
    if st.st_size > MAX_IMAGE_FILE_BYTES:
        raise ValueError(
            f"Image file size ({st.st_size} bytes) exceeds MAX_IMAGE_FILE_BYTES ({MAX_IMAGE_FILE_BYTES})"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(src) as im:
            return _pil_to_rgb_uint8(im)


def _collect_inputs(in_paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in in_paths:
        if has_unsafe_reparse_path(p):
            continue
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            if p.suffix.lower() in SUPPORTED_EXTS:
                files.append(p)
        elif stat.S_ISDIR(st.st_mode):
            root_real = os.path.realpath(p)
            for child in sorted(p.iterdir()):
                if is_reparse_or_symlink(child):
                    continue
                try:
                    cst = os.lstat(child)
                except OSError:
                    continue
                if stat.S_ISREG(cst.st_mode) and child.suffix.lower() in SUPPORTED_EXTS:
                    try:
                        child_real = os.path.realpath(child)
                        if os.path.commonpath([root_real, child_real]) != root_real:
                            continue
                    except ValueError:
                        continue
                    files.append(child)
    return files


def _cmd_clean(args: argparse.Namespace) -> int:
    in_paths = [Path(p) for p in args.in_paths]
    out_dir = Path(args.out_dir)

    if has_unsafe_reparse_path(out_dir):
        print("ERROR: refusing to write through symlink or NTFS reparse point on --out-dir.", file=sys.stderr)
        return 2

    for p in in_paths:
        if not os.path.lexists(p):
            print(f"ERROR: input path does not exist: {sanitize_label(str(p))}", file=sys.stderr)
            return 1
        if has_unsafe_reparse_path(p):
            print(f"ERROR: refusing symlink or NTFS reparse point input: {sanitize_label(str(p))}", file=sys.stderr)
            return 2
        # 防原地覆写红线：目录同名或单图输出到源图所在目录均直接拒绝 Exit 2
        if p.is_dir() and _is_same_path(p, out_dir):
            print("ERROR: refusing in-place overwrite (--out-dir equals input directory).", file=sys.stderr)
            return 2
        if p.is_file() and _is_same_path(p.parent, out_dir):
            print("ERROR: refusing in-place overwrite (--out-dir equals input file directory).", file=sys.stderr)
            return 2

    files = _collect_inputs(in_paths)
    if not files:
        print("ERROR: no supported image files found.", file=sys.stderr)
        return 1

    # 额外检查任何计划输出文件与任何输入文件碰撞，或命中符号链接/重解析点
    planned_outs: list[tuple[Path, Path]] = []
    all_output_targets: list[Path] = []
    seen_names: set[str] = set()
    for src in files:
        ext = ".png" if src.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"} else src.suffix.lower()
        name = f"{src.stem}{ext}"
        if name.lower() in seen_names:
            name = f"{src.stem}_{len(seen_names)}{ext}"
        seen_names.add(name.lower())
        dst = out_dir / name
        all_output_targets.append(dst)
        if args.sheet:
            all_output_targets.append(out_dir / f"{dst.stem}_sheet.png")
        planned_outs.append((src, dst))

    if args.html:
        all_output_targets.append(Path(args.html))
    if args.json_out:
        all_output_targets.append(Path(args.json_out))

    for out_target in all_output_targets:
        if has_unsafe_reparse_path(out_target):
            print("ERROR: refusing to write output through symlink or NTFS reparse point.", file=sys.stderr)
            return 2
        for src in files:
            if _is_same_path(src, out_target):
                print("ERROR: refusing in-place overwrite (output file resolves to input file).", file=sys.stderr)
                return 2
        for in_p in in_paths:
            if _is_same_path(in_p, out_target):
                print("ERROR: refusing in-place overwrite (output resolves to input path).", file=sys.stderr)
                return 2

    if args.html and args.json_out and _is_same_path(Path(args.html), Path(args.json_out)):
        print("ERROR: --html and --json-out cannot point to the same file.", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)

    need_debug = bool(args.sheet or args.html)
    json_items: list[dict[str, Any]] = []
    html_entries: list[dict[str, Any]] = []

    for src, dst in planned_outs:
        rgb_in = _safe_load_rgb_file(src)

        rgb_out, report = clean_image(
            rgb_in,
            moire_strength=args.moire,
            defringe_strength=args.defringe,
            upscale_factor=args.upscale,
            upscale_sharpen=args.upscale_sharpen,
            return_debug=need_debug,
        )

        out_im = Image.fromarray(rgb_out, mode="RGB")
        if dst.suffix.lower() in {".jpg", ".jpeg"}:
            out_im.save(dst, format="JPEG", quality=96, subsampling=0)
        else:
            out_im.save(dst, format="PNG")
        out_hash = sha256_file(dst)

        sheet_name: str | None = None
        if args.sheet:
            sheet_im = build_compare_sheet(
                rgb_in,
                report["_debug"]["pre_upscale"],
                report["_debug"],
                label=src.name,
                crop_size=args.crop_size,
            )
            sheet_path = out_dir / f"{dst.stem}_sheet.png"
            sheet_im.save(sheet_path, format="PNG")
            sheet_name = sheet_path.name

        if args.html:
            html_entries.append(
                _prepare_html_entry(
                    label=src.name,
                    rgb_before=rgb_in,
                    rgb_after=rgb_out,
                    report=report,
                    output_sha256=out_hash,
                    crop_size=args.crop_size,
                )
            )

        clean_report = {k: v for k, v in report.items() if k != "_debug"}
        json_items.append(
            {
                "input_name": sanitize_label(src.name),
                "output_name": sanitize_label(dst.name),
                "sheet_name": sheet_name,
                "output_sha256": out_hash,
                "metrics": clean_report,
            }
        )

    html_out_name: str | None = None
    html_sha: str | None = None
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_doc = render_html_report(html_entries)
        html_path.write_text(html_doc, encoding="utf-8")
        html_out_name = sanitize_label(html_path.name)
        html_sha = sha256_file(html_path)

    payload = {
        "tool": "optical_clean",
        "version": VERSION,
        "params": {
            "moire": args.moire,
            "defringe": args.defringe,
            "upscale": args.upscale,
            "sheet": bool(args.sheet),
        },
        "count": len(json_items),
        "html_report": html_out_name,
        "html_sha256": html_sha,
        "items": json_items,
    }

    if args.json_out:
        jpath = Path(args.json_out)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for item in json_items:
            m = item["metrics"]
            print(
                f"[OK] {item['input_name']} -> {item['output_name']} | "
                f"L*_corr={m['overall']['luma_hf_corr']} | "
                f"moire_red={m['moire']['moire_energy_reduction_pct']}% | "
                f"fringe_red={m['defringe']['total_fringe_reduction_pct']}% | "
                f"non_edge={m['defringe']['non_edge_changed_pct']}% | "
                f"{m['overall']['elapsed_ms']}ms"
            )
    return 0


def _cmd_make_stress(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    if has_unsafe_reparse_path(out_path):
        print("ERROR: refusing to write stress sample through symlink or NTFS reparse point.", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stress_u8, _ = generate_stress_sample(width=args.width, height=args.height)
    Image.fromarray(stress_u8, mode="RGB").save(out_path, format="PNG")
    digest = sha256_file(out_path)
    if args.json:
        print(json.dumps({"output_name": sanitize_label(out_path.name), "size": [args.width, args.height], "sha256": digest}, ensure_ascii=False))
    else:
        print(f"[OK] stress sample generated: {sanitize_label(out_path.name)} ({args.width}x{args.height}) sha256={digest}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="optical_clean.py",
        description="服装商拍 2D 频域抗摩尔纹与光学去紫边实验室 CLI",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_clean = sub.add_parser("clean", help="执行 2D FFT 抗摩尔纹、高对比边缘去紫/绿边与可选非振铃放大")
    p_clean.add_argument("--in", dest="in_paths", required=True, nargs="+", help="输入图片文件或目录（支持传入多个）")
    p_clean.add_argument("--out-dir", required=True, help="输出目录（禁止与源目录相同，防原地覆写 Exit 2）")
    p_clean.add_argument("--moire", type=float, default=0.7, help="2D 频域抗摩尔纹强度 0.0~1.0（默认 0.7）")
    p_clean.add_argument("--defringe", type=float, default=0.7, help="高对比边缘去紫/绿边强度 0.0~1.0（默认 0.7）")
    p_clean.add_argument("--upscale", type=float, default=1.0, help="可选非振铃微细节放大倍率（默认 1.0 不放大）")
    p_clean.add_argument("--upscale-sharpen", type=float, default=0.45, help="非振铃放大微锐化强度（默认 0.45）")
    p_clean.add_argument("--crop-size", type=int, default=160, help="300%% 放大局部裁切 ROI 边长（默认 160）")
    p_clean.add_argument("--sheet", action="store_true", help="为每张样本输出 300%% 放大与频谱对比拼图 PNG")
    p_clean.add_argument("--html", default="", help="输出自包含深蓝灰 300%% 放大前后对比 HTML 报告路径")
    p_clean.add_argument("--json", action="store_true", help="以 JSON 格式向 stdout 输出结构化结果")
    p_clean.add_argument("--json-out", default="", help="同时将结构化 JSON 写入指定文件")
    p_clean.set_defaults(func=_cmd_clean)

    p_stress = sub.add_parser("make-stress", help="生成含人工彩虹摩尔纹与紫/绿边的极端服装合成压力测试图")
    p_stress.add_argument("--out", required=True, help="输出 PNG 路径")
    p_stress.add_argument("--width", type=int, default=640)
    p_stress.add_argument("--height", type=int, default=640)
    p_stress.add_argument("--json", action="store_true")
    p_stress.set_defaults(func=_cmd_make_stress)

    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        Image.UnidentifiedImageError,
        OSError,
    ) as exc:
        print(f"ERROR: {sanitize_message(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
