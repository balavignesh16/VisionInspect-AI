# VisionInspect AI — Dashboard User Guide

## 1. Starting the Application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## 2. Sidebar Controls

- **Select View**: Switch between `Overview`, `Visual Inspection`, `Component Explorer & Detail`, `Registration Diagnostics`, `Reports & Exports`, and `Custom Dataset Upload`.
- **Dataset Root**: Path to the extracted dataset (default `data/raw/AI_sample_CAD`).
- **Test Case & Real-Image Sample**: Select `TestCase1` (`BG_00.png`, `BG_00_TestImage.png`, `BG_00_TestImage2.png`, `BG_00_TestImage3.png`) or `TestCase2` (`BG_00.png`).
- **Inspection Configuration**:
  - `Low-Visibility Threshold (px)` (default `150`): Components below this CAD pixel area are marked `LOW_VISIBILITY`.
  - `Fastener` and `Washer` Present/Absent thresholds: Adjust decision boundaries; scores between them yield `UNCERTAIN`.
- **Run Inspection**: Executes (or retrieves cached) inspection results for the selected sample and configuration.

---

## 3. Dashboard Views

### Overview
Displays dynamically computed KPIs (`Total Mapped`, `PRESENT`, `ABSENT`, `UNCERTAIN`, `LOW_VISIBILITY`, `OCCLUDED (CAD)`, `Inspectable Coverage`), registration status summary, and a category-wise breakdown table and chart (`BOLT`, `NUT`, `WASHER`, `PLATE`, `OTHER`).

### Visual Inspection
Displays `CAD Reference`, `Real Assembly`, `CAD Segmentation Overlay`, `Annotated Real Detection Result`, and `CAD-to-Real Registration Overlay` in either **Side-by-Side Comparison** or **Full-Width Single View** mode.

### Component Explorer & Detail
- Search by component name or stencil ID, and filter by detection status or category.
- Select any component to inspect its **CAD ROI**, **Projected Real-Image ROI**, **Component Binary Mask**, **Heuristic Score (Not Probability)**, **Evidence Quality**, engine explanation, and raw multi-cue measurements.

### Registration Diagnostics
Displays registration method, `Gradient NCC`, `Edge Overlap`, `ECC Correlation`, ORB inliers, the full 3×3 transformation matrix, feature matching visualization, and edge difference visualization. If registration fails, a prominent warning is shown.

### Reports & Exports
Download timestamped `inspection_report.json`, `inspection_report.csv`, and full-resolution PNGs (`Annotated CAD`, `Annotated Real`, `Registration Overlay`).

### Custom Dataset Upload
Upload a custom Real Image, CAD Reference Image, Segmentation Mask, and Component Mapping JSON. The validator checks file presence, image decoding, CAD-to-mask dimension match, mask channel encoding, and JSON stencil mapping before running the inspection engine.
