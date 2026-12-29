# Changelog

## [1.0.0] - 2026-12-29

### Added
- **2D FFT Adaptive Moiré Suppression (`remove_moire`)**: Converts images to D65 CIE `L*a*b*`, strictly freezes `L*` to preserve fabric yarn sharpness, performs Moisan (2011) periodic-plus-smooth decomposition, detects periodic chroma peaks with dual-scale annular CFAR and radial median baselines, applies conjugate-symmetric Gaussian notches, and gates spatial projection with luminance-guided edge preservation.
- **High-Contrast Edge Optical Defringing (`remove_fringing`)**: Restricts detection to a narrow 1–5 px edge band around high-contrast luminance boundaries, compares against non-edge neighborhood baselines to protect solid purple/green garments, and replaces dispersion chroma from tangent/same-side clean neighbors (`non_edge_changed_pct == 0.0`).
- **Anti-Ringing Micro-Detail Upscale (`upscale_clean`)**: Combines Lanczos-3 resampling with bilinear convex-hull anti-ringing clamping and luminance-only bounded unsharp masking to eliminate halo overshoot.
- **Offline Lab Reporting & CLI (`clean`, `make-stress`)**: Supports single-file and directory batch processing, `--sheet` 300% zoom & FFT spectrum comparison strips, `--json` / `--json-out`, and self-contained deep slate-blue interactive 300% zoom HTML reports (`#0f172a` / `#162033`, zero CDNs, zero pure `#000000`, full XSS escaping, path redaction).
- **Security Hardening**: 36 MP / 12,000 px / 64 MiB decompression-bomb & upscale DoS ceilings, `I;16`/RGBA/CMYK fidelity normalization, anti-overwrite / hardlink / symlink / NTFS reparse-point blocking (Exit 2), and cross-platform Windows 8.3 short-path + UTF-8 stdio handling.
- **Tests & CI**: 25 offline unit tests + 4 generic structural privacy tests, dual-OS GitHub Actions CI (`ubuntu-latest` + `windows-latest`, Python 3.12).
