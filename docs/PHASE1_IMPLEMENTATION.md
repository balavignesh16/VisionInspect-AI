# VisionInspect AI — Phase 1: Registration and ROI Verification

This document summarizes the Phase 1 implementation, algorithms, calibration, empirical results across all 5 real-image samples, and honest false-positive / false-negative observations.

---

## 1. Architecture & Modules Implemented

- [registration.py](file:///D:/VisionInspect-AI/src/registration.py): Alpha-aware RGBA compositing, normalized working-resolution edge/gradient registration, ORB+RANSAC homography/affine estimation, ECC refinement, quality metrics, and diagnostic overlays.
- [roi_extractor.py](file:///D:/VisionInspect-AI/src/roi_extractor.py): Binary mask extraction, bounding box & centroid calculation, visibility triage (`OCCLUDED_IN_CAD_VIEW`, `LOW_VISIBILITY`), perspective projection, and padded ROI generation.
- [component_verifier.py](file:///D:/VisionInspect-AI/src/component_verifier.py): Bounded local parallax alignment (`±12 px`) and multi-cue presence scoring (`PRESENT`, `ABSENT`, `UNCERTAIN`, `OCCLUDED_IN_CAD_VIEW`, `LOW_VISIBILITY`).
- [visualizer.py](file:///D:/VisionInspect-AI/src/visualizer.py): Annotated CAD & real-image rendering with consistent status colors (Green=`PRESENT`, Red=`ABSENT`, Yellow=`UNCERTAIN`, Gray=`LOW_VISIBILITY`) and component-level count legends.
- [inspection_pipeline.py](file:///D:/VisionInspect-AI/src/inspection_pipeline.py): End-to-end CLI pipeline exporting per-sample `inspection_report.json` and global [inspection_summary.json](file:///D:/VisionInspect-AI/outputs/phase1/inspection_summary.json).

---

## 2. Alpha-Aware Compositing (`BG_00_TestImage2.png`)

- Original `RGBA` arrays are preserved unmodified on disk and in memory.
- `composite_rgba_alpha_aware()` inspects the alpha channel:
  - In `TestCase1/BG_00_TestImage2.png`, **304** pixels are non-opaque (`56` pixels with `alpha == 0`, `248` pixels with `0 < alpha < 255`), localized at bounding box `(2628, 840, 348, 348)` around the top-right front-face bolt/washer.
  - Non-opaque pixels are composited onto neutral gray `(128, 128, 128)` for processing, and the fraction of non-opaque pixels overlapping each component ROI is recorded in `cues.alpha_non_opaque_fraction`.

---

## 3. Registration Strategy

1. **Normalized Working Space**: CAD, foreground mask (`stencil_map > 0`), and real image are resized proportionally to `max_width = 1000 px` (never hardcoding dataset dimensions), and the resulting 3×3 matrix is rescaled back to full resolution via `S_real_inv @ H_work @ S_cad`.
2. **Gradient-Domain Representation**: Because raw CAD intensities vs. painted metal intensities yield too few ORB matches (`~3` good matches on raw grayscale), features and alignment operate on Gaussian-smoothed Sobel gradient magnitude and Canny edges.
3. **Candidate Transform Selection**:
   - ORB (`nfeatures=3500`) on gradient magnitude masked by `fg_mask` + Lowe ratio test (`0.78`) → RANSAC Homography (with `estimateAffinePartial2D` fallback), optionally refined by `MOTION_HOMOGRAPHY` ECC.
   - Direct `MOTION_AFFINE` ECC from identity, optionally refined by `MOTION_HOMOGRAPHY` ECC.
   - All candidates are validated for positive convex quad area (`0.15x–5.0x`) and scored by `0.65 * gradient_ncc + 0.35 * edge_overlap`.
4. **Failure Safety**: If `gradient_ncc < 0.25` or no valid transform converges, `registration.success = False` and all inspectable components are assigned `UNCERTAIN` (never `ABSENT`).

---

## 4. Verification Methodology & Scoring Formula

For `INSPECTABLE` components (`pixel_area >= 150 px`, configurable):
- **Bounded Local Parallax Search**: Within the expanded ROI, `cv2.matchTemplate(..., TM_CCOEFF_NORMED)` searches `±12 px` around the projected bounding box to absorb 3D out-of-plane parallax without wandering onto distant plate edges.
- **Multi-Cue Measurements**:
  1. `gradient_ncc`: Normalized cross-correlation of Sobel gradient magnitude inside the component mask.
  2. `edge_recall`: Fraction of CAD component edges matched by dilated (5×5) real Canny edges.
  3. `real_edge_density`: Real Canny edge pixel fraction inside the mask relative to CAD edge density.
  4. `local_contrast_ratio`: Intensity std-dev inside the mask vs. surrounding 15×15 annulus.
  5. `gradient_ssim`: Masked contrast+structure similarity on gradient magnitude.
- **Calibrated Score** (`presence_score ∈ [0, 1]`):
  - Normal/fastener components (`< 100,000 px`): `0.30*s_grad + 0.25*s_edge + 0.20*s_density + 0.15*s_contrast + 0.10*s_ssim`
  - Large structural surfaces (`>= 100,000 px`, e.g., `box`, `Side cover-1`): `0.45*s_grad + 0.30*s_edge + 0.25*s_ssim` (avoids penalizing flat painted metal for having lower texture than patterned backgrounds).
  - Thresholds: `PRESENT >= 0.50`, `ABSENT <= 0.30`, `0.30 < UNCERTAIN < 0.50`.

---

## 5. Results Summary Across All Samples

| Case | Real Sample | Reg Method | Grad NCC | PRESENT | ABSENT | UNCERTAIN | LOW_VIS | OCCLUDED |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TestCase1 | `BG_00.png` | `ecc_affine+ecc_homography` | 0.541 | 5 | 5 | 13 | 6 | 3 |
| TestCase1 | `BG_00_TestImage.png` | `ecc_affine` | 0.550 | 4 | 10 | 9 | 6 | 3 |
| TestCase1 | `BG_00_TestImage2.png` | `ecc_affine+ecc_homography` | 0.534 | 4 | 7 | 12 | 6 | 3 |
| TestCase1 | `BG_00_TestImage3.png` | `ecc_affine` | 0.547 | 7 | 6 | 10 | 6 | 3 |
| TestCase2 | `BG_00.png` | `ecc_affine+ecc_homography` | 0.635 | 7 | 2 | 4 | 9 | 10 |

---

## 6. Known Limitations & Honest FP / FN Observations

1. **Empty Circular Holes vs. Installed Bolts (`TestCase2/BG_00.png`)**:
   - `30: Bolts_M8_2` (`0.434`) and `31: Bolts_M8_1` (`0.446`) are visually missing in `BG_00.png` (empty circular holes), and are conservatively flagged `UNCERTAIN` rather than `ABSENT`. Because a drilled circular hole rim still produces circular edges, Phase 1 gradient/edge cues alone do not push empty holes below `0.30`; Phase 2 should add interior-vs-rim radial/hexagonal structure cues.
   - `28: Bolts_M8_4` (bottom-left installed bolt) scored `0.438` (`UNCERTAIN`, a conservative soft miss / FN relative to `PRESENT`) due to subtle lighting/shadow orientation on that bolt head.
2. **Multi-Fragment & Partially Occluded Fasteners (`TestCase1`)**:
   - Several M8/M10 nuts and small washers (`150–700 px`) sit inside the dark box interior or behind the front plate, causing `UNCERTAIN` or `ABSENT` calls even when partially visible in shadow.
   - `TestCase1/BG_00_TestImage.png` correctly drops the missing top-right `large_washer_1` (`10`) from `PRESENT (0.61)` in `BG_00.png` to `ABSENT (0.28)` in `BG_00_TestImage.png`.
3. **Global Planar Registration vs. 3D Parallax**:
   - `registration_overlay.png` confirms pixel-accurate alignment on the dominant front/side faces (`grad_ncc` 0.534–0.635), while out-of-plane internal bolts experience residual parallax handled within `±12 px`.
