# VisionInspect AI — Phase 2.1: Washer Verification Refinement

This document describes the dedicated annular washer verification module ([washer_verifier.py](file:///D:/VisionInspect-AI/src/washer_verifier.py)) and its integration into [fastener_verifier.py](file:///D:/VisionInspect-AI/src/fastener_verifier.py).

---

## 1. Root-Cause Analysis of Phase 2 Washer Failures

Diagnostic crops ([washer_diagnostics_grid.png](file:///D:/VisionInspect-AI/outputs/phase2_1/diagnostics/washer_diagnostics_grid.png)) of `TestCase1` stencils `6..10` revealed why `large_washer_2..5` failed in Phase 2:
1. **Crescent Fragmentation**: Unlike `10: large_washer_1` (a full 277×255 ring), `6, 7, 8, 9` are partially occluded by their hex nut heads in the CAD view, appearing as thin crescent arcs or split fragments.
2. **Unconstrained Template Shift**: Phase 2's `TM_CCOEFF_NORMED` on small crescent patches slid to the `±12 px` boundary (`[12, -5]`, `[-12, 12]`), moving the mask off the washer's true metallic rim.
3. **Missing vs. Present Washer Physics**: A present washer exhibits a sharp circular outer boundary edge and a radial gradient peak relative to the flat metal plate, whereas an absent washer (`BG_00_TestImage.png` stencil `10`) has `0.0` outer edge continuity and `0.26` radial gradient ratio.

---

## 2. Dedicated Annular Washer Verifier (`src/washer_verifier.py`)

`verify_washer_component()` replaces generic patch matching for `WASHER` components while leaving `BOLT`, `NUT`, `PLATE`, and `OTHER` unchanged:
1. **Fragment Clustering (`extract_washer_cluster`)**: Groups nearby washer fragments (`<= 260 px` from the largest fragment, filtering specks `< 30 px`).
2. **Outer Boundary Band (`_extract_outer_boundary_band`)**: Computes the convex hull perimeter adjacent to washer pixels.
3. **Bounded Outer-Boundary Alignment**: Searches `±8 px` (`step=2`) maximizing real Sobel gradient along the outer washer rim.
4. **Five Independent Cues**:
   - `outer_edge_continuity` (`0.35`): fraction of outer washer rim supported by dilated real Canny edges.
   - `radial_gradient_ratio` (`0.25`): mean gradient on outer rim vs. surrounding plate annulus.
   - `annular_edge_density` (`0.15`): Canny edge density in the dilated washer band.
   - `plate_contrast_ratio` (`0.15`): intensity std-dev on washer vs. surrounding plate.
   - `gradient_ncc` (`0.10`): structural gradient correlation on the washer mask.
5. **Score & Uncertainty Separation**: `heuristic_score ∈ [0, 1]` is a normalized heuristic (not a probability); `present_threshold=0.50`, `absent_threshold=0.32`, returning `UNCERTAIN` in `(0.32, 0.50)`.
