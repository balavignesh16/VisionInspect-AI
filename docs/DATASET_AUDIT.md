# VisionInspect AI — Phase 0: Dataset Audit

This document records the empirical findings from inspecting the `AI_sample_CAD` dataset extracted into `data/raw/AI_sample_CAD/` using Python 3.11.9, OpenCV `4.12.0`, NumPy `2.4.3`, and Pillow `12.1.1`. All metrics below are sourced directly from [audit_report.json](file:///D:/VisionInspect-AI/outputs/phase0/audit_report.json).

---

## 1. Archive & File Inventory

Two test cases are present in the dataset:

1. **TestCase1** (`data/raw/AI_sample_CAD/`)
   - `0000.json` (2,832 bytes)
   - `FG_00.png` (CAD reference, 4,756,494 bytes)
   - `Mask_00_00.bmp` (CAD segmentation mask, 48,771,126 bytes)
   - `BG_00.png` (Real assembly, 6,317,610 bytes)
   - `BG_00_TestImage.png` (Real assembly variant, 5,424,269 bytes)
   - `BG_00_TestImage2.png` (Real assembly variant, 5,512,418 bytes)
   - `BG_00_TestImage3.png` (Real assembly variant, 7,236,647 bytes)
2. **TestCase2** (`data/raw/AI_sample_CAD/TestCase2/`)
   - `0000.json` (2,505 bytes)
   - `FG_00.png` (CAD reference, 2,854,266 bytes)
   - `Mask_00_00.bmp` (CAD segmentation mask, 25,259,062 bytes)
   - `BG_00.png` (Real assembly, 5,790,228 bytes)

---

## 2. Image Technical Properties

| Case | File | Dimensions (W×H) | Channels | PIL Mode | Dtype | Alpha Present | Alpha Min/Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TestCase1 | `FG_00.png` | 4032 × 3024 | 4 | `RGBA` | `uint8` | Yes | `[255, 255]` |
| TestCase1 | `Mask_00_00.bmp` | 4032 × 3024 | 3 | `RGB` | `uint8` | No | N/A |
| TestCase1 | `BG_00.png` | 4032 × 3024 | 4 | `RGBA` | `uint8` | Yes | `[255, 255]` |
| TestCase1 | `BG_00_TestImage.png` | 4032 × 3024 | 4 | `RGBA` | `uint8` | Yes | `[255, 255]` |
| TestCase1 | `BG_00_TestImage2.png` | 4032 × 3024 | 4 | `RGBA` | `uint8` | Yes | `[0, 255]` |
| TestCase1 | `BG_00_TestImage3.png` | 4032 × 3024 | 4 | `RGBA` | `uint8` | Yes | `[255, 255]` |
| TestCase2 | `FG_00.png` | 2902 × 2176 | 4 | `RGBA` | `uint8` | Yes | `[255, 255]` |
| TestCase2 | `Mask_00_00.bmp` | 2902 × 2176 | 3 | `RGB` | `uint8` | No | N/A |
| TestCase2 | `BG_00.png` | 2902 × 2176 | 4 | `RGBA` | `uint8` | Yes | `[255, 255]` |

### Key Technical Findings
- **CAD & Mask Dimension Match**: `FG_00.png` and `Mask_00_00.bmp` match exactly in both cases (`4032×3024` in TestCase1, `2902×2176` in TestCase2).
- **Alpha Channel Behavior**: All PNG files are 4-channel `RGBA`, but only `BG_00_TestImage2.png` contains non-opaque alpha values (`[0, 255]`). All other PNGs have uniform `255` alpha (opaque black background in `FG_00.png`).

---

## 3. Mask Channel Encoding

In both `TestCase1/Mask_00_00.bmp` and `TestCase2/Mask_00_00.bmp`, **the three RGB channels do NOT encode the same stencil values**:

| Case | OpenCV B (ch 0) | OpenCV G (ch 1) | OpenCV R (ch 2) | Unique Stencils in R |
| :--- | :---: | :---: | :---: | :---: |
| TestCase1 | `[0]` only | `[0]` only | `[0, 1..28, 32]` | 30 (0 + 29 components) |
| TestCase2 | `[0]` only | `[0]` only | `[0, 2, 4, 5, 7..9, 11, 14..17, 19, 21..25, 28..32]` | 23 (0 + 22 components) |

**Implication**: Any downstream pipeline converting `Mask_00_00.bmp` with standard grayscale (`cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`) would attenuate stencil IDs by `0.299` and corrupt integer label lookups. Stencil extraction **must** read the active channel (`R` / OpenCV index `2`) directly, or dynamically verify which channel carries the stencil IDs.

---

## 4. JSON Mapping & Component Visibility Audit

- **Component Count**: Both `0000.json` files define **32** components (`StencilValue` 1–32, all `NodeId: 0`).
- **Filename Discrepancy**: `TestCase2/0000.json` uses top-level key `"0000_00.bmp"` while the actual mask file on disk is `Mask_00_00.bmp`. `parse_component_mapping()` handles this via fallback single-key resolution without modifying original files.
- **Unmapped Non-Zero Values**: `0` in both cases (every non-zero mask pixel maps to a valid JSON component).
- **JSON Stencils Absent from 2D Mask (Occluded / Out-of-View)**:
  - **TestCase1** (3 missing): `29` (`hex nut style 1 gradeab_iso-7_BRep_1.001`), `30` (`...002`), `31` (`...027`).
  - **TestCase2** (10 missing): `1` (`Side cover 2`), `3` (`Large_washer-2`), `6` (`Large_washer-5`), `10` (`Nuts_M10_5`), `12` (`Nuts_M10_3`), `13` (`Nuts_M10_2`), `18` (`Bolts_M10_2`), `20` (`Nuts_M8_6`), `26` (`Bolts_M8_6`), `27` (`Bolts_M8_5`).

### Extreme Scale Imbalance & Multi-Fragment Bounding Boxes
- **TestCase1** (`12,192,768` total pixels):
  - Largest: `[02] box` = `2,672,169 px` (`21.916%`).
  - Visible front-face hex nuts (`[22]`–`[26]`): `20,102`–`31,493 px` (`0.16%`–`0.26%`).
  - Large washers (`[06]`–`[10]`): `12,775`–`25,535 px` (`0.10%`–`0.21%`).
  - Tiny/partially occluded fasteners: `[28]` (`18 px`), `[14]` (`72 px`), `[19]` (`84 px`), `[15]` (`105 px`), `[21]` (`109 px`), `[18]` (`114 px`), `[03] slanted_plate` (`358 px`).
  - Note: Several components (e.g., `[01] side_cover`, `[04] small_washer_2`, `[11] M10_nuts_5`) have large bounding boxes spanning across the assembly because they are split into disconnected visible slivers around occluding parts. Connected-component analysis should be used alongside bounding boxes in Phase 1.
- **TestCase2** (`6,314,752` total pixels):
  - Largest: `[32] Box` = `1,683,406 px` (`26.658%`), `[02] Side cover-1` = `543,870 px` (`8.613%`).
  - Visible M8 bolts (`[28]`–`[31]`): `11,617`–`12,333 px` (`0.18%`–`0.20%`).
  - Tiny/partially occluded fasteners: `[11] Nuts_M10_4` (`24 px`), `[25] Nuts_M8_1` (`30 px`), `[05] Large_washer-4` (`37 px`), `[04] Large_washer-3` (`40 px`), `[07] Large_washer-1` (`58 px`), `[14] Nuts_M10_1` (`60 px`).

---

## 5. Visual Inspection of Real vs. CAD Samples

Observations from [TestCase1 contact_sheet.png](file:///D:/VisionInspect-AI/outputs/phase0/TestCase1/contact_sheet.png) and [TestCase2 contact_sheet.png](file:///D:/VisionInspect-AI/outputs/phase0/TestCase2/contact_sheet.png):

- **Camera Perspective & Orientation**:
  - In both test cases, the CAD camera viewpoint is closely matched to the real camera pose (front-top-down angled view in TestCase1; near-orthogonal side view in TestCase2), with minor translation, scale, and perspective differences (e.g., TestCase1 real photos sit slightly lower and include a bottom base rail).
- **Lighting & Material Appearance**:
  - CAD renderings have flat/matte synthetic colors (`FG_00.png` dark blue-teal in TestCase1; blue/magenta/gold in TestCase2).
  - Real assemblies are uniformly gray painted/bare metal with specular highlights, shadows inside the enclosure, and surface texture/scratches.
- **Background Differences**:
  - CAD images have a uniform pure-black `(0, 0, 0)` background.
  - Real images have cluttered indoor backgrounds: patterned fabric/tablecloth with a pillow in TestCase1; a red/yellow floral cushion on a stool with a wall outlet and laptop in TestCase2.
- **Observed Visual Differences (Requires Algorithmic Validation)**:
  - **TestCase1**: `BG_00.png` shows all 5 front-face bolt+washer assemblies. `BG_00_TestImage.png` appears to have the top-right front-face bolt/washer absent (uniform gray patch). `BG_00_TestImage2.png` and `BG_00_TestImage3.png` show subtle local appearance/compositing differences on the top-right and top-left bolts respectively.
  - **TestCase2**: `FG_00.png` shows 4 M8 bolts mounted on `Side cover-1`, whereas `BG_00.png` shows 2 empty circular holes at the top-left and top-right of the side cover and only the bottom 2 bolts installed.
- **Registration Feasibility**: High. Because the viewpoint is closely aligned and dominant faces are planar, global 2D registration (edge/contour or cross-domain feature matching + homography/affine refinement) followed by local per-component alignment is feasible.
