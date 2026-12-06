# VisionInspect AI — Final Submission Audit

## 1. Project Summary

**VisionInspect AI** is a CAD-to-real industrial component inspection prototype built in Python 3.11 using OpenCV, NumPy, Pillow, Pandas, Matplotlib, and Streamlit. The repository implements **Problem 1** (2D CAD-to-real image registration, component presence/absence verification, ground-truth evaluation, and an interactive industrial dashboard) across Phases 0–3, and provides a **proposed architecture** for **Problem 2** (3D position and dimensional tolerance verification) in [PROBLEM_2_ARCHITECTURE.md](PROBLEM_2_ARCHITECTURE.md).

---

## 2. Problem 1 Implementation Summary

- **Phase 0 (Dataset Audit)**: Audited all 9 images and 2 JSON files across `TestCase1` (`4032×3024`) and `TestCase2` (`2902×2176`), uncovering Red-channel stencil encoding (BGR index `2`), `TestCase2` JSON filename mismatch (`0000_00.bmp` vs. `Mask_00_00.bmp`), `BG_00_TestImage2.png` non-opaque alpha region, and CAD-view occlusions.
- **Phase 1 (Registration & ROI Verification)**: Implemented gradient-domain ORB+RANSAC homography, affine fallback, ECC refinement, alpha-aware RGBA compositing, visibility triage (`OCCLUDED_IN_CAD_VIEW`, configurable `LOW_VISIBILITY`), and failure-safe `UNCERTAIN` fallback.
- **Phase 2 & 2.1 (Component & Washer Refinement)**: Added primary connected-component isolation, inner-core vs. outer-rim empty-hole detection, modular `BOLT`/`NUT`/`WASHER`/`PLATE`/`OTHER` strategies, and dedicated 5-cue annular washer verification (`src/washer_verifier.py`).
- **Phase 3 (Streamlit Dashboard)**: Built a dark industrial UI (`app.py`, `src/app/`) with Overview KPIs, Visual Inspection, Component Explorer & Detail, Registration Diagnostics, JSON/CSV/PNG exports, and validated Custom Dataset Upload.

---

## 3. Problem 1 Evaluation Results (Phase 2.1)

Evaluated against manual visual ground truth ([GROUND_TRUTH.md](GROUND_TRUTH.md)) across all 5 supplied real-image samples (`outputs/phase2_1/evaluation_summary.json`):

- **Evaluable Ground-Truth Observations**: **56** (`52 PRESENT`, `4 ABSENT`; `UNVERIFIABLE` occluded/shadowed items excluded)
- **Selective Precision** *(among decided `PRESENT`/`ABSENT` predictions)*: **1.0000** (`TP=38, FP=0, TN=3, FN=9`)
- **Selective Recall** *(among decided predictions)*: **0.8085**
- **Selective F1**: **0.8941**
- **Decision Coverage**: **89.29%** (`50/56` decided; `6` `UNCERTAIN`)
- **All-Ground-Truth Recall** *(`TP / 52`, uncertain not counted as success)*: **0.7308**
- **All-Ground-Truth Accuracy** *(`(TP + TN) / 56`)*: **0.7321**

> **Scope & Interpretation**: Selective metrics exclude `UNCERTAIN` predictions from the decided-prediction denominator, whereas all-ground-truth metrics evaluate against the full `56`-item ground-truth set. These figures are empirical measurements on the supplied 5-image sample dataset, not production reliability claims.

---

## 4. Problem 2 Proposed Architecture Summary

Problem 2 ([PROBLEM_2_ARCHITECTURE.md](PROBLEM_2_ARCHITECTURE.md)) proposes a metric 3D metrology pipeline (not implemented) comprising: CAD `STEP`/`IGES`/`STL` ingestion → calibrated multi-view/3D point-cloud acquisition → $P_{\text{world}} = R \times P_{\text{camera}} + t$ coordinate alignment → FPFH + RANSAC + Point-to-Plane ICP 3D registration → 6-DoF pose and primitive dimensional estimation → uncertainty-aware tolerance engine (`PASS` / `FAIL` / `REVIEW_REQUIRED`) → traceable metrology reporting.

---

## 5. Implemented vs. Proposed Feature Matrix

| Capability | Status | Location / Notes |
| :--- | :--- | :--- |
| Dataset audit & stencil channel detection | **Implemented & Tested** | `src/audit.py`, `src/dataset_loader.py` |
| 2D cross-domain CAD-to-real registration | **Implemented & Tested** | `src/registration.py` |
| ROI projection & visibility triage | **Implemented & Tested** | `src/roi_extractor.py` |
| Component & empty-hole verification | **Implemented & Tested** | `src/fastener_verifier.py` |
| Dedicated annular washer verification | **Implemented & Tested** | `src/washer_verifier.py` |
| Ground-truth evaluation metrics | **Implemented & Tested** | `src/evaluation.py` |
| Dark industrial Streamlit dashboard & exports | **Implemented & Tested** | `app.py`, `src/app/` |
| STEP/IGES CAD B-rep ingestion | **Proposed Only** | `docs/PROBLEM_2_ARCHITECTURE.md` |
| 3D point-cloud acquisition & ICP registration | **Proposed Only** | `docs/PROBLEM_2_ARCHITECTURE.md` |
| 6-DoF pose & metric dimensional metrology | **Proposed Only** | `docs/PROBLEM_2_ARCHITECTURE.md` |
| Guard-banded tolerance engine (`PASS`/`FAIL`/`REVIEW`) | **Proposed Only** | `docs/PROBLEM_2_ARCHITECTURE.md` |

---

## 6. Test Execution Results

- Command: `python -m unittest discover -s tests -v`
- Result: **25 / 25 tests passing** across `test_phase0.py` (4), `test_phase1.py` (4), `test_phase2.py` (5), `test_phase2_1.py` (6), and `test_phase3.py` (6).

---

## 7. Dashboard Verification Status

- Verified via `streamlit.testing.v1.AppTest` (`test_streamlit_apptest_startup`) and live headless browser verification at `http://localhost:8501` across Overview, Visual Inspection, and Component Explorer & Detail with zero Python exceptions or broken images.

---

## 8. Known Limitations

1. Heuristic scores `[0.0, 1.0]` are normalized multi-cue evidence scores, not calibrated probabilities.
2. Single-view 2D images cannot verify `OCCLUDED_IN_CAD_VIEW` (`0` px) components or measure true 3D $Z$-depth / metric dimensions.
3. Thin metallic washers on matching painted metal plates still exhibit `9` false negatives when `ecc_affine` leaves corner perspective offsets.
4. Small evaluation sample size (`5` real images, `56` evaluable GT components).

---

## 9. Repository Structure

See [README.md](../README.md#architecture) for the complete directory tree (`app.py`, `src/`, `tests/`, `docs/`, `data/raw/`, `outputs/`, `.streamlit/`, `.gitignore`, `requirements.txt`).

---

## 10. Clean Setup & Run Instructions

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

---

## 11. Final Submission Checklist

- [x] Phase 0–3 modules preserved without destabilizing detection logic
- [x] Original dataset files in `AI_sample_CAD/` and `data/raw/AI_sample_CAD/` preserved unmodified
- [x] All 25 unit & integration tests passing
- [x] Streamlit dashboard verified (`streamlit run app.py`)
- [x] Problem 2 architecture and Mermaid diagrams documented (`docs/PROBLEM_2_ARCHITECTURE.md`)
- [x] `.gitignore` configured for clean GitHub repository
- [x] Zero hardcoded machine paths or credentials
