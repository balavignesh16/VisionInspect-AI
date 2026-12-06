# VisionInspect AI — Phase 2: Detection Improvement Implementation

This document details the Phase 2 fastener-specific verification improvements implemented in [fastener_verifier.py](file:///D:/VisionInspect-AI/src/fastener_verifier.py) and [evaluation.py](file:///D:/VisionInspect-AI/src/evaluation.py), while preserving all Phase 0 and Phase 1 modules intact.

---

## 1. Root-Cause Findings from Phase 1 Analysis

1. **Multi-Fragment Mask Dilution (`TestCase2` Bolts `28` and `29`)**:
   - Inspecting `TestCase2/BG_00.png` crops revealed that `28: Bolts_M8_4` and `29: Bolts_M8_3` have tiny disconnected CAD slivers on the far-left box edge in addition to the main bolt heads on the side cover.
   - Using the full bounding box across disconnected fragments caused the ROI to span `616×290` and `1332×872` of mostly empty metal plate.
   - **Fix**: `_extract_primary_fragment()` runs `cv2.connectedComponentsWithStats()` on each projected mask and isolates the largest connected component.
2. **Empty Circular Holes vs. Installed Bolts (`TestCase2` Bolts `30` and `31`)**:
   - Empty holes (`30: Bolts_M8_2`, `31: Bolts_M8_1`) exhibit a smooth, uniform gray interior (`inner_core_edge_density < 0.015`, `center_laplacian_energy < 8.0`) surrounded by a single circular rim edge.
   - Installed bolts (`28`, `29`, and `TestCase1` hex heads) exhibit strong internal structure (hexagonal facets, stamped markings, specular shading) inside the inner 55% core.

---

## 2. Component-Specific Verification Strategies

`classify_component_category()` routes each inspectable component to a dedicated strategy:
- **`BOLT` & `NUT`**:
  - Evaluates internal structural evidence (`inner_core_edge_density`, `center_laplacian_energy`, `hex_contour_score` via `cv2.approxPolyDP`), boundary evidence (`gradient_ncc`, `edge_recall`, `cv2.HoughCircles`), and `ring_contrast_score`.
  - Explicitly flags `empty_hole_likely = True` when the inner core is smooth (`core_edge < 0.015` and `core_lap < 8.0`) and caps heuristic score `<= 0.28` (`ABSENT`).
- **`WASHER`**:
  - Evaluates annular/ring alignment (`gradient_ncc`, `edge_recall`, `ring_contrast_score`, `gradient_ssim`) without requiring core interior edges.
- **`PLATE` (`box`, `Side cover-1`, `>= 100,000 px`)**:
  - Evaluates global/regional structural alignment (`0.45*s_grad + 0.30*s_edge + 0.25*s_ssim`).
- **`OTHER`**:
  - Balanced multi-cue heuristic (`gradient_ncc`, `edge_recall`, `ring_contrast_score`, `gradient_ssim`).

---

## 3. Heuristic Score vs. Evidence Quality

- `heuristic_score ∈ [0.0, 1.0]` is a **normalized multi-cue evidence score**, **not** a calibrated probability.
- `evidence_quality ∈ [0.0, 1.0]` is tracked separately (`0.5 * area_factor + 0.5 * registration_factor`).
- Thresholds are configurable via `FastenerConfig` (`present_threshold=0.52`, `absent_threshold=0.34`, `hole_core_edge_min=0.015`, `max_parallax_shift_px=12`, `min_fragment_area_px=80`).
- Failed registration always returns `UNCERTAIN` (`evidence_quality=0.0`), never `ABSENT`.
