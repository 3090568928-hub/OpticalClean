#!/usr/bin/env python3
"""
test_optical_clean.py — 服装商拍 2D 频域抗摩尔纹与光学去紫边实验室全量离线单测 (25 项)
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import math
import os
import re
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import optical_clean as oc


class TestOpticalCleanLab(unittest.TestCase):
    def test_01_lab_roundtrip_exact(self) -> None:
        rng = np.random.default_rng(42)
        rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        # 加上极端纯黑/纯白/纯红/纯绿/纯蓝/纯紫样本
        rgb[0, 0] = [0, 0, 0]
        rgb[0, 1] = [255, 255, 255]
        rgb[0, 2] = [255, 0, 0]
        rgb[0, 3] = [0, 255, 0]
        rgb[0, 4] = [0, 0, 255]
        rgb[0, 5] = [160, 50, 190]

        lab = oc.rgb_to_lab(rgb)
        self.assertAlmostEqual(float(lab[0, 1, 0]), 100.0, places=3)
        self.assertAlmostEqual(float(lab[0, 1, 1]), 0.0, places=2)
        self.assertAlmostEqual(float(lab[0, 1, 2]), 0.0, places=2)

        back = oc.lab_to_rgb(lab)
        max_err = int(np.abs(back.astype(np.int16) - rgb.astype(np.int16)).max())
        self.assertEqual(max_err, 0, f"Lab roundtrip max error expected 0, got {max_err}")

    def test_02_periodic_smooth_exact_reconstruction(self) -> None:
        yy, xx = np.mgrid[0:128, 0:160].astype(np.float64)
        u = 0.4 * xx - 0.25 * yy + 15.0 * np.sin(2.0 * math.pi * xx / 16.0)
        P, S = oc.periodic_smooth_decompose(u)
        recon_err = float(np.max(np.abs((P + S) - u)))
        self.assertLess(recon_err, 1e-10)
        # P 的左右边界跳变应显著小于原图 u
        jump_orig = float(np.mean(np.abs(u[:, -1] - u[:, 0])))
        jump_p = float(np.mean(np.abs(P[:, -1] - P[:, 0])))
        self.assertLess(jump_p, jump_orig * 0.2)

    def test_03_moire_strength_zero_exact_identity(self) -> None:
        stress, _ = oc.generate_stress_sample(256, 256)
        out, metrics = oc.remove_moire(stress, strength=0.0)
        self.assertEqual(metrics["max_abs_diff"], 0)
        self.assertEqual(metrics["luma_hf_corr"], 1.0)
        self.assertTrue(np.array_equal(out, stress))

    def test_04_defringe_strength_zero_exact_identity(self) -> None:
        stress, _ = oc.generate_stress_sample(256, 256)
        out, metrics = oc.remove_fringing(stress, strength=0.0)
        self.assertEqual(metrics["max_abs_diff"], 0)
        self.assertEqual(metrics["non_edge_changed_pct"], 0.0)
        self.assertTrue(np.array_equal(out, stress))

    def test_05_moire_synthetic_knit_rainbow_suppression(self) -> None:
        h, w = 320, 320
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        # 高频针织细条纹亮度 + 干净中性浅灰布料
        base_L = np.clip(135.0 + 22.0 * np.sin(2.0 * math.pi * xx / 4.0) + 12.0 * np.sin(2.0 * math.pi * yy / 5.0), 40, 220)
        clean = np.stack([base_L - 4, base_L, base_L + 4], axis=-1).clip(0, 255).astype(np.uint8)
        lab = oc.rgb_to_lab(clean)
        # 注入强斜向双频彩虹伪色摩尔纹
        lab[..., 1] += 24.0 * np.sin(2.0 * math.pi * (0.075 * xx + 0.032 * yy))
        lab[..., 2] += 24.0 * np.cos(2.0 * math.pi * (0.075 * xx + 0.032 * yy))
        dirty = oc.lab_to_rgb(lab)

        fixed, metrics = oc.remove_moire(dirty, strength=0.8)
        self.assertGreaterEqual(metrics["luma_hf_corr"], 0.99, f"L* HF corr dropped: {metrics}")
        self.assertGreaterEqual(metrics["moire_energy_reduction_pct"], 60.0, f"Moire reduction too low: {metrics}")
        self.assertGreaterEqual(metrics["detected_peak_count"], 2)

        # 空域色度向干净真值显著收敛
        lab_c = oc.rgb_to_lab(clean)
        lab_d = oc.rgb_to_lab(dirty)
        lab_f = oc.rgb_to_lab(fixed)
        err_before = float(np.mean(np.hypot(lab_d[..., 1] - lab_c[..., 1], lab_d[..., 2] - lab_c[..., 2])))
        err_after = float(np.mean(np.hypot(lab_f[..., 1] - lab_c[..., 1], lab_f[..., 2] - lab_c[..., 2])))
        self.assertLess(err_after, err_before * 0.35, f"Chroma error before={err_before:.2f}, after={err_after:.2f}")

    def test_06_moire_horizontal_and_vertical_peaks(self) -> None:
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        base = np.full((h, w, 3), 140.0, dtype=np.float64)
        base += (14.0 * np.sin(2.0 * math.pi * xx / 4.0))[..., None]
        clean = np.clip(base, 0, 255).astype(np.uint8)
        lab = oc.rgb_to_lab(clean)
        # 纯水平与纯垂直彩虹条纹（检验 Moisan 分解下正交轴摩尔纹不漏检）
        lab[..., 1] += 20.0 * np.sin(2.0 * math.pi * xx / 16.0)
        lab[..., 2] += 18.0 * np.sin(2.0 * math.pi * yy / 14.0)
        dirty = oc.lab_to_rgb(lab)

        fixed, metrics = oc.remove_moire(dirty, strength=0.8)
        self.assertGreaterEqual(metrics["luma_hf_corr"], 0.99)
        self.assertGreaterEqual(metrics["moire_energy_reduction_pct"], 60.0, f"Axis moire metrics: {metrics}")

    def test_07_moire_preserves_solid_color_garment(self) -> None:
        # 干净的拼色衣物（无任何摩尔纹）
        img = np.full((256, 256, 3), (242, 240, 236), dtype=np.uint8)
        img[40:216, 48:208] = (68, 108, 132)
        img[40:90, 90:166] = (245, 245, 243)
        fixed, metrics = oc.remove_moire(img, strength=0.8)
        self.assertGreaterEqual(metrics["luma_hf_corr"], 0.995)
        self.assertLess(metrics["mean_abs_diff"], 1.0, f"Clean garment altered unexpectedly: {metrics}")
        # 衣身主体均值漂移极小
        body_drift = float(np.abs(fixed[110:190, 70:180].astype(np.float64).mean(axis=(0, 1)) - np.array([68, 108, 132])).max())
        self.assertLess(body_drift, 1.0)

    def test_08_defringe_purple_edge_elimination(self) -> None:
        h, w = 256, 256
        img = np.full((h, w, 3), (246, 246, 246), dtype=np.uint8)
        img[48:208, 56:200] = (42, 46, 52)
        # 在左、上高对比边缘注入 3px 强烈紫边
        img[48:208, 54:57] = (195, 70, 225)
        img[46:49, 56:200] = (190, 68, 220)

        fixed, metrics = oc.remove_fringing(img, strength=0.85)
        self.assertGreaterEqual(metrics["purple_fringe_reduction_pct"], 65.0, f"Purple fringe metrics: {metrics}")
        self.assertLess(metrics["non_edge_changed_pct"], 1.0)
        self.assertEqual(metrics["non_edge_changed_pct"], 0.0)
        self.assertGreaterEqual(metrics["luma_hf_corr"], 0.99)

    def test_09_defringe_green_edge_elimination(self) -> None:
        h, w = 256, 256
        img = np.full((h, w, 3), (246, 246, 246), dtype=np.uint8)
        img[48:208, 56:200] = (38, 40, 44)
        # 在右、下高对比边缘注入 3px 强烈绿边
        img[48:208, 199:202] = (65, 220, 72)
        img[207:210, 56:200] = (62, 215, 70)

        fixed, metrics = oc.remove_fringing(img, strength=0.85)
        self.assertGreaterEqual(metrics["green_fringe_reduction_pct"], 65.0, f"Green fringe metrics: {metrics}")
        self.assertLess(metrics["non_edge_changed_pct"], 1.0)
        self.assertEqual(metrics["non_edge_changed_pct"], 0.0)

    def test_10_defringe_protects_purple_and_green_garment_body(self) -> None:
        # 白色棚拍背景上的纯紫色衣身与纯绿色衣身（自身就是紫/绿，不是光学色散！）
        h, w = 256, 320
        img = np.full((h, w, 3), (245, 245, 245), dtype=np.uint8)
        img[40:216, 28:148] = (146, 62, 182)  # 紫色毛衣主体
        img[40:216, 172:292] = (58, 168, 86)  # 绿色卫衣主体

        fixed, metrics = oc.remove_fringing(img, strength=0.9)
        self.assertLess(metrics["non_edge_changed_pct"], 1.0)
        # 紫色与绿色衣服主体内部 100% 零改动
        purple_interior_diff = int(np.abs(fixed[50:206, 38:138].astype(np.int16) - img[50:206, 38:138].astype(np.int16)).max())
        green_interior_diff = int(np.abs(fixed[50:206, 182:282].astype(np.int16) - img[50:206, 182:282].astype(np.int16)).max())
        self.assertEqual(purple_interior_diff, 0, "Purple garment interior was modified!")
        self.assertEqual(green_interior_diff, 0, "Green garment interior was modified!")
        # 整块紫色与绿色衣服（含轮廓）平均改动极微
        purple_all_mean = float(np.abs(fixed[40:216, 28:148].astype(np.float64) - img[40:216, 28:148].astype(np.float64)).mean())
        green_all_mean = float(np.abs(fixed[40:216, 172:292].astype(np.float64) - img[40:216, 172:292].astype(np.float64)).mean())
        self.assertLess(purple_all_mean, 1.0, f"Purple garment boundary damaged: {purple_all_mean}")
        self.assertLess(green_all_mean, 1.0, f"Green garment boundary damaged: {green_all_mean}")

    def test_11_defringe_tangent_real_chroma_replacement(self) -> None:
        # 浅牛仔蓝衣身与纯白背景交界处，仅中段 50px 出现紫边；应沿切线采样到真实浅蓝/白而非死黑
        h, w = 220, 220
        img = np.full((h, w, 3), (245, 245, 245), dtype=np.uint8)
        img[30:190, 90:190] = (92, 138, 178)  # 浅牛仔蓝
        img[85:135, 89:92] = (188, 74, 214)   # 局部紫边
        fixed, metrics = oc.remove_fringing(img, strength=0.9)
        self.assertGreaterEqual(metrics["purple_fringe_reduction_pct"], 65.0)
        # 修复后紫边区紫色差值 (min(R,B) - G) 应大幅下降
        patch_before = img[85:135, 89:92].astype(np.float64)
        patch_after = fixed[85:135, 89:92].astype(np.float64)
        p_before = float(np.mean(np.maximum(0.0, np.minimum(patch_before[..., 0], patch_before[..., 2]) - patch_before[..., 1])))
        p_after = float(np.mean(np.maximum(0.0, np.minimum(patch_after[..., 0], patch_after[..., 2]) - patch_after[..., 1])))
        self.assertLess(p_after, p_before * 0.35)

    def test_12_stress_sample_full_pipeline(self) -> None:
        stress, meta = oc.generate_stress_sample(480, 480)
        fixed, report = oc.clean_image(stress, moire_strength=0.8, defringe_strength=0.8)
        self.assertGreaterEqual(report["overall"]["luma_hf_corr"], 0.99, f"Stress L* corr: {report}")
        self.assertGreaterEqual(report["moire"]["moire_energy_reduction_pct"], 60.0, f"Stress moire: {report['moire']}")
        self.assertGreaterEqual(report["defringe"]["purple_fringe_reduction_pct"], 60.0, f"Stress defringe: {report['defringe']}")
        self.assertGreaterEqual(report["defringe"]["green_fringe_reduction_pct"], 60.0, f"Stress defringe: {report['defringe']}")
        self.assertLess(report["defringe"]["non_edge_changed_pct"], 1.0)

        # 紫色织物对照块内部色差极小（不被误伤）
        pv_mask = meta["purple_cloth_interior"]
        pv_diff = float(np.abs(fixed[pv_mask].astype(np.float64) - meta["clean_ref"][pv_mask].astype(np.float64)).mean())
        self.assertLess(pv_diff, 4.0, f"Purple reference cloth interior drifted: {pv_diff}")

    def test_13_upscale_clean_zero_halo_and_identity(self) -> None:
        # 1) 1.0x sharpen=0 严格零误差
        img = np.full((128, 128, 3), (240, 240, 240), dtype=np.uint8)
        img[32:96, 32:96] = (32, 36, 42)
        same, m0 = oc.upscale_clean(img, scale=1.0, sharpen=0.0)
        self.assertTrue(np.array_equal(same, img))
        self.assertEqual(m0["halo_overshoot_max"], 0.0)

        # 2) 2.0x 锐利黑白阶跃边缘测试无振铃白边 Halo
        up, m2 = oc.upscale_clean(img, scale=2.0, sharpen=0.55)
        self.assertEqual(up.shape, (256, 256, 3))
        self.assertEqual(m2["dst_size"], [256, 256])
        self.assertLess(m2["halo_pixels_pct"], 0.5, f"Halo overshoot detected: {m2}")
        # 暗方块外部纯白区不出现超出 245 的炸白 Halo，内部暗区不出现低于 28 的炸黑振铃
        self.assertLessEqual(int(up.max()), 243)
        self.assertGreaterEqual(int(up.min()), 29)

    def test_14_cli_refuses_inplace_overwrite_file_and_dir_exit2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "shirt.png"
            img = np.full((96, 96, 3), (120, 130, 140), dtype=np.uint8)
            Image.fromarray(img).save(src)
            h_before = oc.sha256_file(src)

            # 单图输出到原图父目录 -> Exit 2
            res1 = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(src), "--out-dir", str(tdir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res1.returncode, 2, f"Expected exit 2 for file in-place, got {res1.returncode}: {res1.stderr}")
            self.assertEqual(oc.sha256_file(src), h_before)

            # 目录输出到自身 -> Exit 2
            res2 = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(tdir), "--out-dir", str(tdir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res2.returncode, 2, f"Expected exit 2 for dir in-place, got {res2.returncode}: {res2.stderr}")

    def test_15_cli_clean_json_sheet_and_html_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            in_dir = tdir / "in"
            out_dir = tdir / "out"
            in_dir.mkdir()
            stress, _ = oc.generate_stress_sample(256, 256)
            src = in_dir / "knit_sample.png"
            Image.fromarray(stress).save(src)
            html_out = tdir / "report.html"

            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "optical_clean.py"),
                    "clean",
                    "--in",
                    str(src),
                    "--out-dir",
                    str(out_dir),
                    "--moire",
                    "0.7",
                    "--defringe",
                    "0.7",
                    "--sheet",
                    "--html",
                    str(html_out),
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(res.returncode, 0, f"CLI failed: {res.stderr}")
            data = json.loads(res.stdout)
            self.assertEqual(data["count"], 1)
            item = data["items"][0]
            self.assertEqual(item["output_name"], "knit_sample.png")
            self.assertEqual(item["sheet_name"], "knit_sample_sheet.png")
            self.assertTrue((out_dir / "knit_sample.png").is_file())
            self.assertTrue((out_dir / "knit_sample_sheet.png").is_file())
            self.assertTrue(html_out.is_file())
            self.assertEqual(item["output_sha256"], oc.sha256_file(out_dir / "knit_sample.png"))
            self.assertGreaterEqual(item["metrics"]["overall"]["luma_hf_corr"], 0.99)

    def test_16_html_security_slate_theme_no_cdn_no_black_no_setinterval_xss_redaction(self) -> None:
        stress, _ = oc.generate_stress_sample(192, 192)
        cleaned, report = oc.clean_image(stress, moire_strength=0.7, defringe_strength=0.7, return_debug=True)
        evil_label = "\\".join(["C:", "Users", "SecretAdmin", "Desktop", 'shirt_<script>alert("xss")</script>.png'])
        entry = oc._prepare_html_entry(
            label=evil_label,
            rgb_before=stress,
            rgb_after=cleaned,
            report=report,
            output_sha256="a" * 64,
            crop_size=96,
        )
        doc = oc.render_html_report([entry], title='测试报告 <img src=x onerror=alert(1)>')

        # 1) 深蓝灰精修主题色存在
        self.assertIn("#0f172a", doc)
        self.assertIn("#162033", doc)
        # 2) 严禁纯黑底
        self.assertNotIn("#000000", doc.lower())
        self.assertIsNone(re.search(r"#000(?![0-9a-fA-F])", doc))
        self.assertIsNone(re.search(r"rgba?\(\s*0\s*,\s*0\s*,\s*0", doc, re.IGNORECASE))
        # 3) 严禁外网 CDN / 外部链接
        self.assertNotIn("http://", doc.lower())
        self.assertNotIn("https://", doc.lower())
        self.assertNotIn("//cdn", doc.lower())
        # 4) 严禁 setInterval
        self.assertNotIn("setInterval", doc)
        # 5) 完整 XSS 转义
        self.assertNotIn('<script>alert("xss")</script>', doc)
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", doc)
        self.assertNotIn("<img src=x onerror=alert(1)>", doc)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", doc)
        # 6) 绝对路径全面脱敏
        self.assertNotIn("SecretAdmin", doc)
        self.assertIsNone(re.search(r"[A-Za-z]:\\", doc))

    def test_17_cli_directory_batch_processing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            in_dir = tdir / "batch_in"
            out_dir = tdir / "batch_out"
            in_dir.mkdir()
            s1, _ = oc.generate_stress_sample(192, 192)
            s2 = np.full((160, 160, 3), (235, 232, 228), dtype=np.uint8)
            s2[30:130, 30:130] = (80, 100, 115)
            Image.fromarray(s1).save(in_dir / "a_stress.png")
            Image.fromarray(s2).save(in_dir / "b_clean.jpg", quality=95)

            res = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(in_dir), "--out-dir", str(out_dir), "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            payload = json.loads(res.stdout)
            self.assertEqual(payload["count"], 2)
            self.assertTrue((out_dir / "a_stress.png").is_file())
            self.assertTrue((out_dir / "b_clean.jpg").is_file())

    def test_18_no_pycache_bytecode_written(self) -> None:
        self.assertTrue(sys.dont_write_bytecode)
        root_pycache = REPO_ROOT / "__pycache__"
        tests_pycache = Path(__file__).resolve().parent / "__pycache__"
        self.assertFalse(root_pycache.exists(), f"Unexpected __pycache__ found at {root_pycache}")
        self.assertFalse(tests_pycache.exists(), f"Unexpected __pycache__ found at {tests_pycache}")

    def test_19_moire_zero_collar_bleed_boundary(self) -> None:
        """验证空间-频域保边门控彻底阻断强摩尔纹向紧邻纯白翻领边界反相泄露。"""
        stress, meta = oc.generate_stress_sample(400, 400)
        fixed, metrics = oc.remove_moire(stress, strength=0.8)
        self.assertGreaterEqual(metrics["luma_hf_corr"], 0.99)
        self.assertGreaterEqual(metrics["moire_energy_reduction_pct"], 60.0)
        # 检查紧贴针织布边界上方 3~15 px 的纯白翻领区域（最易受全局 FFT 泄露的位置）
        collar_x0, collar_x1 = int(400 * 0.32), int(400 * 0.68)
        collar_y1 = int(400 * 0.31)
        band_after = fixed[collar_y1 - 15 : collar_y1 - 3, collar_x0:collar_x1].astype(np.float64)
        band_ref = meta["clean_ref"][collar_y1 - 15 : collar_y1 - 3, collar_x0:collar_x1].astype(np.float64)
        bleed_mean = float(np.abs(band_after - band_ref).mean())
        self.assertLess(bleed_mean, 0.8, f"Collar boundary bleed too high: {bleed_mean:.3f}")

    def test_20_security_decompression_bomb_and_upscale_dos_guards(self) -> None:
        """[OC-CONF-01] 验证 DecompressionBomb 超限尺寸、超大放大倍率与截断坏图防护及路径脱敏。"""
        self.assertEqual(Image.MAX_IMAGE_PIXELS, oc.MAX_IMAGE_PIXELS)

        # 1) upscale_clean 拒绝极端倍率、NaN 与超像素上限输出
        small = np.full((128, 128, 3), 120, dtype=np.uint8)
        with self.assertRaises(ValueError):
            oc.upscale_clean(small, scale=16.0)
        with self.assertRaises(ValueError):
            oc.upscale_clean(small, scale=float("nan"))
        big_valid = np.zeros((2000, 2000, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            oc.upscale_clean(big_valid, scale=4.0)  # 8000x8000 = 64MP > 36MP

        # 2) generate_stress_sample 拒绝 0x0 与超限尺寸
        with self.assertRaises(ValueError):
            oc.generate_stress_sample(0, 640)
        with self.assertRaises(ValueError):
            oc.generate_stress_sample(15000, 15000)

        # 3) 构造最小离线超限尺寸 PNG 头 (20000 x 16, 仅百余字节) 与截断坏图，验证 CLI Exit 2 且不泄露用户路径
        def _png_chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            in_dir = tdir / "SecretAdminFolder"
            out_dir = tdir / "out"
            in_dir.mkdir()
            ihdr = struct.pack(">IIBBBBB", 20000, 1, 8, 2, 0, 0, 0)
            raw_row = zlib.compress(b"\x00" + (b"\x80\x80\x80" * 20000), level=9)
            wide_png = in_dir / "wide_bomb.png"
            wide_png.write_bytes(b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", raw_row) + _png_chunk(b"IEND", b""))

            res_wide = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(wide_png), "--out-dir", str(out_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(res_wide.returncode, 2)
            self.assertNotIn("SecretAdminFolder", res_wide.stderr)

            corrupt_png = in_dir / "corrupt.png"
            corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\ntruncated_garbage")
            res_corrupt = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(corrupt_png), "--out-dir", str(out_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(res_corrupt.returncode, 2)
            self.assertNotIn("SecretAdminFolder", res_corrupt.stderr)
            self.assertNotIn("Traceback", res_corrupt.stderr)

    def test_21_security_reparse_point_junction_blocked_in_and_out(self) -> None:
        """[OC-CONF-02] 验证 Windows NTFS Junction / ReparsePoint 在输入扫描与输出写出两侧均被严格阻断。"""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            outside = tdir / "outside_zone"
            outside.mkdir()
            Image.fromarray(np.full((48, 48, 3), 180, dtype=np.uint8)).save(outside / "outside.png")

            in_dir = tdir / "in_dir"
            in_dir.mkdir()
            Image.fromarray(np.full((48, 48, 3), 90, dtype=np.uint8)).save(in_dir / "inside.png")

            if os.name == "nt":
                junc_in = tdir / "junc_in"
                p1 = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc_in), str(outside)], capture_output=True, text=True)
                if p1.returncode == 0 and junc_in.exists():
                    try:
                        # 直接将 Junction 作为 --in 传入 -> 必须 Exit 2 拒绝
                        res_in = subprocess.run(
                            [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(junc_in), "--out-dir", str(tdir / "out1")],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(res_in.returncode, 2)
                        self.assertFalse((tdir / "out1" / "outside.png").exists())

                        # 将 Junction 作为 --out-dir 传入 -> 必须 Exit 2 拒绝写穿
                        res_out = subprocess.run(
                            [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(in_dir), "--out-dir", str(junc_in)],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(res_out.returncode, 2)
                        self.assertFalse((outside / "inside.png").exists())
                    finally:
                        os.rmdir(junc_in)
            else:
                sym_in = tdir / "sym_in"
                os.symlink(outside, sym_in)
                try:
                    res_in = subprocess.run(
                        [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(sym_in), "--out-dir", str(tdir / "out1")],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res_in.returncode, 2)
                    self.assertFalse((tdir / "out1" / "outside.png").exists())

                    res_out = subprocess.run(
                        [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "clean", "--in", str(in_dir), "--out-dir", str(sym_in)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res_out.returncode, 2)
                    self.assertFalse((outside / "inside.png").exists())
                finally:
                    sym_in.unlink()

            # 同步验证 lstat FILE_ATTRIBUTE_REPARSE_POINT 位判别
            fake_st = mock.MagicMock()
            fake_st.st_mode = 0o100644
            fake_st.st_file_attributes = oc.FILE_ATTRIBUTE_REPARSE_POINT
            with mock.patch("os.lstat", return_value=fake_st):
                self.assertTrue(oc.is_reparse_or_symlink(in_dir / "inside.png"))

    def test_22_security_json_out_and_hardlink_overwrite_blocked(self) -> None:
        """[OC-CONF-02] 验证 --json-out 与 NTFS 硬链接别名均无法原地覆盖破坏源图。"""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            in_dir = tdir / "in"
            out_dir = tdir / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            src = in_dir / "garment.png"
            Image.fromarray(np.full((64, 64, 3), (110, 120, 130), dtype=np.uint8)).save(src)
            sha_orig = oc.sha256_file(src)

            # 1) --json-out 指向输入源图 -> Exit 2 且源图字节零改动
            res_j = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "optical_clean.py"),
                    "clean",
                    "--in",
                    str(src),
                    "--out-dir",
                    str(out_dir),
                    "--json-out",
                    str(src),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_j.returncode, 2)
            self.assertEqual(oc.sha256_file(src), sha_orig)

            # 2) 输出目标为指向源图的硬链接 (os.link) -> samefile 拦截 Exit 2 且源图零破坏
            hardlink_dst = out_dir / "garment.png"
            os.link(src, hardlink_dst)
            res_hl = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "optical_clean.py"),
                    "clean",
                    "--in",
                    str(src),
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_hl.returncode, 2)
            self.assertEqual(oc.sha256_file(src), sha_orig)

    def test_23_16bit_grayscale_and_rgba_cmyk_mode_fidelity(self) -> None:
        """[OC-CONF-03] 验证 16-bit PNG (I;16)、RGBA 透明图层与 CMYK 模式正常量化不发生全白过曝截断。"""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 16-bit 线性渐变 (0..65535)
            arr16 = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
            p16 = tdir / "studio16.png"
            Image.fromarray(arr16).save(p16)

            rgb16 = oc._safe_load_rgb_file(p16)
            self.assertEqual(rgb16.shape, (64, 64, 3))
            self.assertEqual(rgb16.dtype, np.uint8)
            self.assertAlmostEqual(float(rgb16.mean()), 127.5, delta=1.5)
            self.assertLess(float((rgb16 == 255).mean()), 0.02)

            # RGBA 透明底带脏底层像素 -> 应干净合成到纯白棚拍底
            rgba = np.zeros((32, 32, 4), dtype=np.uint8)
            rgba[..., :3] = (12, 240, 19)  # alpha=0 下的脏绿底色
            rgba[..., 3] = 0
            rgba[8:24, 8:24] = (60, 80, 100, 255)
            p_rgba = tdir / "cutout.png"
            Image.fromarray(rgba, mode="RGBA").save(p_rgba)
            rgb_alpha = oc._safe_load_rgb_file(p_rgba)
            self.assertTrue(np.all(rgb_alpha[0, 0] == 255))
            self.assertTrue(np.all(rgb_alpha[12, 12] == np.array([60, 80, 100], dtype=np.uint8)))

            # CMYK TIFF
            cmyk = Image.new("CMYK", (32, 32), (20, 10, 0, 30))
            p_cmyk = tdir / "cmyk.tif"
            cmyk.save(p_cmyk)
            rgb_cmyk = oc._safe_load_rgb_file(p_cmyk)
            self.assertEqual(rgb_cmyk.shape, (32, 32, 3))

    def test_24_html_title_unc_and_unix_path_redaction_and_uri_escape(self) -> None:
        """[OC-CONF-03] 验证 HTML 报告标题对 UNC / Unix 路径同样脱敏且 Data URI 属性严格转义。"""
        stress, _ = oc.generate_stress_sample(128, 128)
        cleaned, report = oc.clean_image(stress, moire_strength=0.5, defringe_strength=0.5, return_debug=True)
        entry = oc._prepare_html_entry("sample.png", stress, cleaned, report, "b" * 64, crop_size=64)
        entry["uri_zoom_after"] = 'data:image/png;base64,AAAA" onerror="alert(1)'

        doc_unc = oc.render_html_report([entry], title=r"\\fileserver\PrivateShare\SecretUser\batch_report")
        doc_unix = oc.render_html_report([entry], title="/home/secret_alice/studio/report")
        self.assertNotIn("SecretUser", doc_unc)
        self.assertNotIn("PrivateShare", doc_unc)
        self.assertNotIn('onerror="alert(1)"', doc_unc)
        self.assertIn("&quot; onerror=&quot;alert(1)", doc_unc)
        self.assertNotIn("secret_alice", doc_unix)

    def test_25_cli_version_flag(self) -> None:
        res = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "optical_clean.py"), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(oc.__version__, res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
