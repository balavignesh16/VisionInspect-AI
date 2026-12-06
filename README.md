# VisionInspect AI

**CAD-to-Real Component Inspection System** — an industrial computer vision prototype that aligns CAD reference renderings and stencil segmentation masks with physical assembly photographs to verify component presence (`PRESENT`, `ABSENT`, `UNCERTAIN`, `LOW_VISIBILITY`, `OCCLUDED_IN_CAD_VIEW`).

---

## Problem Statement

Physical manufactured assemblies photographed on shop floors differ from synthetic CAD renderings in lighting, surface texture, specular reflections, background clutter, and camera perspective. VisionInspect AI registers CAD geometry to real photographs without requiring deep-learning training data, projects each CAD component mask into the real image, and evaluates multi-cue structural evidence to detect missing fasteners, empty holes, and uncertain observations.

---

## Features

- **Cross-Domain CAD-to-Real Registration**: Gradient-domain ORB+RANSAC homography, affine fallback, and ECC refinement with quality metrics (`gradient_ncc`, `edge_overlap_score`, `ecc_correlation`) and failure-safe `UNCERTAIN` fallback.
- **Component-Specific Verification**: Modular strategies for `BOLT`, `NUT`, `WASHER` (dedicated annular contour/radial-gradient verifier), `PLATE`, and `OTHER`, including inner-core vs. outer-rim discrimination for empty circular holes.
- **Visibility Triage**: Automatic separation of `OCCLUDED_IN_CAD_VIEW` (`0` px in CAD mask) and configurable `LOW_VISIBILITY` (`< 150` px) components.
- **Alpha-Aware RGBA Handling**: Preserves original RGBA images while compositing non-opaque regions cleanly.
- **Industrial Streamlit Dashboard**: Dark-themed multi-view UI with Overview KPIs, Visual Inspection, searchable Component Explorer & Detail, Registration Diagnostics, JSON/CSV/PNG report downloads, and validated Custom Dataset Upload.

---

## Architecture

```text
VisionInspect-AI/
├── app.py                        # Streamlit entry point
├── .streamlit/config.toml        # Dark industrial theme config
├── data/raw/AI_sample_CAD/       # Original dataset (preserved unmodified)
├── docs/
│   ├── DATASET_AUDIT.md          # Phase 0 empirical audit
│   ├── COMPUTER_VISION_STRATEGY.md
│   ├── PHASE1_IMPLEMENTATION.md
│   ├── GROUND_TRUTH.md
│   ├── PHASE2_IMPLEMENTATION.md
│   ├── EVALUATION_REPORT.md
│   ├── PHASE2_1_IMPLEMENTATION.md
│   ├── PHASE2_1_EVALUATION.md
│   ├── USER_GUIDE.md             # Dashboard operator guide
│   ├── PROBLEM_2_ARCHITECTURE.md # Proposed 3D metrology architecture
│   └── FINAL_SUBMISSION_AUDIT.md # Final submission audit & checklist
├── outputs/                      # Phase 0, 1, 2, 2.1, and app exports
├── src/
│   ├── dataset_loader.py         # Discovery & JSON/image loading
│   ├── audit.py                  # Technical & mask-channel audit
│   ├── visualize.py              # Phase 0 deterministic visualizations
│   ├── registration.py           # Cross-domain CAD-to-real registration
│   ├── roi_extractor.py          # Visibility triage & ROI projection
│   ├── component_verifier.py     # Phase 1 multi-cue verifier
│   ├── washer_verifier.py        # Phase 2.1 annular washer verifier
│   ├── fastener_verifier.py      # Phase 2/2.1 modular component verifier
│   ├── visualizer.py             # Status-colored annotation renderer
│   ├── inspection_pipeline.py    # Phase 1 CLI pipeline
│   ├── evaluation.py             # Phase 2/2.1 ground-truth evaluator
│   └── app/
│       ├── components.py         # Engine integration & upload validation
│       ├── report_generator.py   # JSON, CSV & PNG export builders
│       └── dashboard.py          # Streamlit UI pages
├── tests/                        # Phase 0, 1, 2, 2.1, and 3 unit tests
└── requirements.txt
```

---

## Technology Stack

- **Python 3.11**
- **Computer Vision**: OpenCV (`4.12+`), NumPy (`2.x`), Pillow
- **Dashboard & Reporting**: Streamlit, Pandas, Matplotlib

---

## Installation

### Prerequisites
- **Python 3.11** (64-bit)

### Virtual Environment Setup & Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## How to Run

### Launch the Industrial Inspection Dashboard
```powershell
streamlit run app.py
```

### Regenerate Phase 0–2.1 Outputs
```powershell
python -m src.run_phase0 --dataset-root data/raw/AI_sample_CAD --output-root outputs/phase0
python -m src.inspection_pipeline --dataset-root data/raw/AI_sample_CAD --output-root outputs/phase1
python -m src.evaluation --dataset-root data/raw/AI_sample_CAD --output-root outputs/phase2_1
```

### Run All Unit & Integration Tests
```powershell
python -m unittest discover -s tests -v
```

---

## Dataset Format

Each test case directory contains:
- `FG_00.png` — CAD reference rendering (`RGBA`)
- `Mask_00_00.bmp` — CAD segmentation mask (stencil IDs encoded in the Red channel, BGR index `2`)
- `0000.json` — Component mapping (`Name`, `StencilValue`, `NodeId`)
- `BG_00*.png` — Real physical assembly photographs

---

## Sample Outputs (Phase 2.1 Ground-Truth Evaluation)

Across `56` evaluable ground-truth components in all 5 supplied real images:
- **Selective Precision**: `1.0000` (`FP = 0`)
- **Selective Recall**: `0.8085` | **Selective F1**: `0.8941` | **Coverage**: `89.29%` (`50/56`)
- **`BOLT` / `NUT` / `PLATE` Selective F1**: `1.0000`
- **`WASHER` Selective F1**: `0.5714`

---

## Known Limitations

- Heuristic scores in `[0.0, 1.0]` are normalized multi-cue evidence scores, **not** calibrated statistical probabilities.
- Components with `0` pixels in the 2D CAD mask (`OCCLUDED_IN_CAD_VIEW`) cannot be verified from a single camera view.
- Thin metallic washers resting on matching painted metal plates can suffer reduced recall when global registration falls back to affine-only alignment.
- Failed registration conservatively classifies inspectable components as `UNCERTAIN` rather than `ABSENT`.

---

## Problem 2 — Proposed 3D Position and Dimensional Verification Architecture

> **Implementation Status:** Problem 2 is a **proposed architecture only** (`NOT implemented` in the current codebase). All running code and evaluation metrics in this repository pertain to **Problem 1** (2D CAD-to-real presence verification).

### Why 2D Inspection Is Insufficient for Complete 3D Verification
A single ordinary 2D image collapses depth ($Z$) via perspective projection, coupling object scale with unknown camera distance and foreshortening out-of-plane lengths and circular holes. Reliable 3D position (`X, Y, Z, roll, pitch, yaw`) and metric dimensional verification (`length, width, height, diameter, hole spacing`) require calibrated 3D sensing and CAD B-rep/mesh geometry.

### Proposed Architecture & Technologies
- **Pipeline Stages**: CAD Model Ingestion (`STEP`/`IGES`/`STL`) → Calibrated Physical Acquisition (multi-view cameras / structured-light 3D scanner) → Coordinate Alignment (`P_world = R × P_camera + t`) → 3D Registration (FPFH + RANSAC + Point-to-Plane ICP) → Component Pose & Primitive Dimension Estimation → Uncertainty-Aware Tolerance Engine (`PASS` / `FAIL` / `REVIEW_REQUIRED`) → Traceable Reporting.
- **Proposed Stack** *(separate from current Problem 1 dependencies)*: **Open CASCADE** (CAD parsing), **Open3D / PCL** (point-cloud registration & primitive fitting), **OpenCV** (camera calibration & undistortion), **NumPy**, and industrial 3D depth/structured-light sensors.
- **Full Design Document**: See [docs/PROBLEM_2_ARCHITECTURE.md](docs/PROBLEM_2_ARCHITECTURE.md) and [docs/FINAL_SUBMISSION_AUDIT.md](docs/FINAL_SUBMISSION_AUDIT.md).
