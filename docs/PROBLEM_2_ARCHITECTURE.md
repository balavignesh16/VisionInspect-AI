# Problem 2 — Proposed 3D Position & Dimensional Verification Architecture

> **Scope Note:** This document describes a **proposed future architecture** for Problem 2 (3D component position and dimensional verification). **3D measurement, point-cloud registration, and dimensional tolerance inspection are NOT implemented** in the current repository. The existing codebase implements **Problem 1** (2D CAD-to-real image registration and component presence verification).

---

## 1. Problem Overview

Problem 1 verifies *whether* CAD-listed components are present or absent in 2D photographs. **Problem 2** addresses a stricter metrology requirement: verifying whether every physical component is assembled at the **correct 3D position and orientation** and conforms to **nominal CAD dimensions** within engineering tolerances.

A **single ordinary 2D image cannot reliably establish every 3D coordinate or physical dimension**: perspective projection collapses depth ($Z$), unknown camera-to-part distance couples scale with depth, and out-of-plane tilts foreshorten lengths and circular diameters into ellipses. Therefore, Problem 2 requires calibrated multi-view / 3D sensing, explicit CAD B-rep/mesh geometry, rigid 3D registration, and uncertainty-aware tolerance evaluation.

---

## 2. Objectives

1. Ingest native 3D CAD assemblies (`STEP`, `IGES`, `STL`) with part hierarchy, nominal dimensions, and reference frames.
2. Acquire calibrated physical 3D geometry (structured-light / depth point clouds and/or calibrated multi-view stereo) alongside distortion-corrected 2D imagery.
3. Align physical observations to the CAD assembly frame via coarse geometric feature matching and Iterative Closest Point (ICP) refinement.
4. Estimate per-component 6-DoF pose (`X, Y, Z, roll, pitch, yaw`) and geometric dimensions (length, width, height, diameter, hole position, inter-component spacing).
5. Evaluate deviations against configurable component-specific tolerances (`PASS`, `FAIL`, `REVIEW_REQUIRED`) with measurement uncertainty propagation and full traceability.

---

## 3. Proposed System Architecture

The proposed system extends VisionInspect AI from a 2D pixel-space verification pipeline into a metric 3D metrology pipeline organized into seven decoupled stages:

1. **CAD Model Ingestion**: Parses `STEP`/`IGES`/`STL`, extracts B-rep/mesh primitives, part IDs, nominal poses, and nominal dimensions in the CAD reference frame.
2. **Physical Data Acquisition**: Captures calibrated 2D images and 3D point clouds using intrinsic/extrinsic calibration, lens undistortion, and controlled illumination.
3. **Coordinate Transformation & Alignment**: Maps sensor observations from camera/sensor frames into a unified metric world frame.
4. **3D Registration**: Computes coarse rigid alignment (e.g., FPFH + RANSAC) followed by fine ICP refinement against the CAD surface model.
5. **Pose & Dimensional Estimation**: Fits segmented physical point clouds/primitives to each CAD component to extract 6-DoF pose and metric dimensions.
6. **Tolerance-Based Decision Engine**: Compares deviations and uncertainty intervals against nominal CAD tolerances to emit `PASS`, `FAIL`, or `REVIEW_REQUIRED`.
7. **Reporting & Traceability**: Archives nominal vs. measured values, deviations, calibration metadata, timestamps, and visual/point-cloud snapshots.

---

## 4. Architecture Diagram

### High-Level End-to-End Data Flow

```mermaid
flowchart LR
    CAD["CAD Model (STEP / IGES / STL)"] --> INGEST["1. CAD Ingestion & Geometry Extraction"]
    PHYS["Physical Assembly (Calibrated Cameras + 3D Scanner)"] --> ACQ["2. Acquisition & Lens Undistortion"]

    INGEST -->|"Nominal Mesh, B-Rep, Component Poses & Dimensions"| REG["4. 3D Registration (FPFH + RANSAC + ICP)"]
    ACQ -->|"Calibration Params (K, R, t, Distortion)"| ALIGN["3. Coordinate Alignment"]
    ACQ -->|"Point Cloud & Undistorted Images"| ALIGN
    ALIGN -->|"Metric World Point Cloud"| REG

    REG -->|"Rigid Transform T_cam_to_cad & Residual RMSE"| EST["5. Component Pose & Dimension Estimation"]
    INGEST -->|"Nominal Component Specs"| EST

    EST -->|"Measured Pose, Dimensions & Uncertainty"| TOL["6. Tolerance-Based Decision Engine"]
    TOL -->|"PASS / FAIL / REVIEW_REQUIRED"| REP["7. Traceable Inspection Report & Snapshots"]
```

### Detailed 3D Registration, Pose & Dimensional Verification Flow

```mermaid
flowchart TD
    S1["Input: Calibrated World Point Cloud P_world & CAD Mesh M_cad"] --> S2["Downsample & Estimate Surface Normals"]
    S2 --> S3["Compute FPFH Geometric Descriptors"]
    S3 --> S4["RANSAC Global Initial Alignment"]
    S4 --> S5["Point-to-Plane ICP Refinement"]
    S5 --> Q{"Registration RMSE <= Max Threshold?"}
    Q -->|"No"| FAIL_REG["Mark Assembly REVIEW_REQUIRED (Registration Unreliable)"]
    Q -->|"Yes"| S6["Segment Point Cloud per CAD Component ROI"]
    S6 --> S7["Fit Primitive / Local ICP per Component"]
    S7 --> S8["Extract 6-DoF Pose (X,Y,Z,R,P,Y) & Dimensions (L,W,H,D)"]
    S8 --> S9["Compute Deviation = Measured - Nominal"]
    S9 --> S10{"Scan Coverage & Uncertainty Valid?"}
    S10 -->|"No (Occlusion / Sparse Points)"| REV["Status: REVIEW_REQUIRED"]
    S10 -->|"Yes"| S11{"|Deviation| <= Allowed Tolerance?"}
    S11 -->|"Yes"| PASS["Status: PASS"]
    S11 -->|"No"| FAIL["Status: FAIL"]
```

---

## 5. Module-by-Module Explanation

### A. CAD Model Ingestion
- **Inputs**: `STEP` / `IGES` (preferred for exact B-rep surfaces, cylinders, holes, and assembly hierarchy) or `STL` (triangulated mesh fallback).
- **Responsibilities**:
  - Parse assembly tree to assign unique component IDs and names (replacing manual `0000.json` stencil lists).
  - Extract the **CAD Reference Coordinate System**, nominal 6-DoF component transforms, and nominal geometric features (plane normals, cylinder axes/diameters, bounding dimensions, hole centers).
  - Export a unified **CAD Inspection Manifest** (JSON + sampled reference point cloud / mesh).

### B. Physical Data Acquisition
- **2D vs. 3D Necessity**:
  - *When 2D is sufficient*: Planar presence/absence checks on a known front face with fixed camera-to-part geometry (Problem 1).
  - *When 3D is necessary*: Measuring $Z$ height, depth, out-of-plane tilt, 3D hole-to-hole spacing, or inspecting multi-depth assemblies where a single 2D view suffers perspective foreshortening and scale ambiguity.
- **Hardware & Calibration**:
  - Calibrated industrial cameras (known intrinsic matrix $K$ and lens distortion coefficients $k_1, k_2, p_1, p_2$) with controlled diffuse lighting to suppress metallic specular glare.
  - Multi-viewpoint camera rig or structured-light / laser-triangulation 3D scanner producing dense metric point clouds $(X, Y, Z)$ in millimeters.

### C. Coordinate Transformation and Registration
- **Coordinate Frames**: Image $(u, v)$ → Camera $(X_c, Y_c, Z_c)$ → World $(X_w, Y_w, Z_w)$ → CAD $(X_{cad}, Y_{cad}, Z_{cad})$.
- **Relationship to Phase 1**: Phase 1 estimates a 2D projective homography / affine matrix in pixel space (`src/registration.py`). Problem 2 replaces 2D image warps with metric 3D rigid transforms $SE(3)$ (`R`, `t`) estimated via geometric features + ICP.

### D. Component Position Verification
- Per-component local ICP or primitive fitting estimates observed pose $(\hat{t}, \hat{R})$ relative to nominal CAD pose $(t_{nom}, R_{nom})$:
  - Translation error: $\Delta X, \Delta Y, \Delta Z$ and Euclidean offset $\|\hat{t} - t_{nom}\|_2$.
  - Angular deviation: $\Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}$ and geodesic rotation angle $\theta = \arccos((\text{tr}(R_{nom}^T \hat{R}) - 1) / 2)$.

### E. Dimensional Verification
- Extracts metric dimensions directly from calibrated 3D primitives fitted to segmented component point clouds:
  - **Plates/Boxes**: Fitted planes / oriented bounding boxes for Length, Width, Height, and flatness.
  - **Bolts/Washers/Holes**: Fitted cylinders and circles for Diameter, thread/head protrusion height, hole center $(X, Y, Z)$, and center-to-center spacing between adjacent fasteners.

### F. Tolerance-Based Decision Engine
- Evaluates each measured attribute against configurable component-specific tolerances (`PASS`, `FAIL`, `REVIEW_REQUIRED`), incorporating scan completeness and calibration uncertainty.

### G. Reporting and Traceability
- Generates immutable audit records containing CAD nominal values, measured values, signed deviations, tolerance limits, final status, calibration metadata, UTC timestamp, and annotated 2D/3D snapshots.

---

## 6. Coordinate Systems and Transformations

A 3D point observed in the camera frame maps to the world/CAD frame via a rigid transformation:

$$P_{\text{world}} = R \times P_{\text{camera}} + t$$

where $R \in SO(3)$ is a $3 \times 3$ rotation matrix and $t \in \mathbb{R}^3$ is a metric translation vector. Projection back onto an undistorted calibrated 2D camera image uses the intrinsic matrix $K$:

$$s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \left( R_{\text{ext}} P_{\text{world}} + t_{\text{ext}} \right)$$

---

## 7. 3D Registration Strategy

1. **Coarse Initial Alignment**: Downsample both the CAD reference point cloud and acquired physical point cloud (voxel grid), compute surface normals and Fast Point Feature Histograms (FPFH), and run RANSAC to find a coarse rigid transform without requiring manual fiducials.
2. **Fine ICP Refinement**: Refine the transform using **Point-to-Plane ICP** (with robust Huber/Tukey loss to reject background table/fixture clutter).
3. **Validation Gate**: Reject registration if point-cloud overlap ratio is too low or inlier RMSE exceeds the calibration budget, routing the assembly to `REVIEW_REQUIRED` (preserving Problem 1's safety rule: never mark missing/failed due to bad registration).

---

## 8. Position Verification

For each component $i$, local pose refinement aligns the CAD component sub-mesh to its segmented neighborhood in the registered physical point cloud:
- **Translation Deviation**: $\Delta p_i = \hat{p}_i - p_{i,\text{nom}} = (\Delta X, \Delta Y, \Delta Z)$
- **Orientation Deviation**: $\Delta \theta_i = \text{geodesic\_angle}(R_{i,\text{nom}}, \hat{R}_i)$ plus Euler $(\Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw})$ in the component's local frame.

---

## 9. Dimensional Verification

Measurements are extracted from fitted geometric primitives rather than raw bounding boxes:
- **Linear Dimensions (L, W, H)**: Distance between opposing fitted parallel planes on plates/brackets.
- **Hole & Fastener Diameters**: Least-squares / RANSAC cylinder or 3D circle fit on rim/shank points.
- **Hole Position & Spacing**: Euclidean distance between fitted cylinder axes and nominal CAD datum planes.
- **Uncertainty**: Combined measurement uncertainty $u_c$ combines sensor noise, calibration reprojection error, and local ICP residual.

---

## 10. Tolerance and Decision Logic

For each inspected dimension or pose parameter:

$$\text{Deviation} = \text{Measured Value} - \text{CAD Nominal Value}$$

$$\text{PASS if } |\text{Deviation}| \le \text{Allowed Tolerance}$$

With measurement uncertainty $U$ (guard-banding):
- **`PASS`**: $|\text{Deviation}| + U \le \text{Allowed Tolerance}$ and sufficient point coverage.
- **`FAIL`**: $|\text{Deviation}| - U > \text{Allowed Tolerance}$ with high-confidence point fit.
- **`REVIEW_REQUIRED`**: Measurement falls within the uncertainty guard-band around the tolerance limit, scan coverage is incomplete (occlusion), or registration RMSE exceeds threshold.

### Illustrative Hypothetical Tolerance Examples *(Not Actual Assignment Requirements)*
| Component | Attribute | Hypothetical Nominal | Hypothetical Tolerance | Outcome Rule |
| :--- | :--- | :---: | :---: | :--- |
| `Side cover-1` | X/Y Position | $(0.0, 0.0)\text{ mm}$ | $\pm 0.50\text{ mm}$ | `PASS` if $\|\Delta\| \le 0.50\text{ mm}$ |
| `Side cover-1` | Tilt (Roll/Pitch) | $0.0^\circ$ | $\pm 1.0^\circ$ | `PASS` if $\|\Delta \theta\| \le 1.0^\circ$ |
| `Bolts_M8_1` | Hole Diameter | $8.40\text{ mm}$ | $\pm 0.15\text{ mm}$ | `FAIL` if $D < 8.25$ or $D > 8.55\text{ mm}$ |

---

## 11. Error Handling and Uncertainty

- **Incomplete Scans / Self-Occlusion**: Multi-view fusion reduces blind spots; components with insufficient point density (`< min_points`) are marked `REVIEW_REQUIRED`, never `FAIL`.
- **Calibration Drift**: Periodic checkerboard/sphere-bar verification checks reprojection RMSE before inspection runs.
- **Specular Metallic Reflections**: Polarized lighting + structured-light multi-exposure HDR prevents missing points on bare steel fasteners.

---

## 12. Reporting and Traceability

Each inspection run exports an immutable JSON/PDF/CSV metrology package containing:
- Part serial/batch ID, UTC timestamp, operator/station ID.
- Sensor & calibration metadata (camera intrinsics/extrinsics, calibration date, registration RMSE).
- Per-component table: CAD Nominal, Measured Value, Deviation, Uncertainty, Tolerance Limit, and Status (`PASS` / `FAIL` / `REVIEW_REQUIRED`).
- Linked evidence: 2D overlay image and 3D point-cloud deviation heatmap snapshot.

---

## 13. Suggested Technology Stack

| Layer | Current Implemented Stack (Problem 1) | Proposed Problem 2 Stack *(Not Installed)* |
| :--- | :--- | :--- |
| **Language** | Python 3.11 | Python 3.11 + C++ extensions where needed |
| **CAD Ingestion** | JSON stencil map + rendered `FG_00.png` & `Mask_00_00.bmp` | **Open CASCADE (`pythonocc-core` / `OCP`)** for STEP/IGES B-rep |
| **2D Vision & Calibration** | OpenCV, NumPy, Pillow | OpenCV (`calibrateCamera`, `undistort`, stereo/PnP) |
| **3D Point-Cloud Processing** | *Not implemented* | **Open3D** or **PCL** (FPFH, RANSAC, ICP, plane/cylinder fitting) |
| **Sensors** | Standard 2D RGB/RGBA images | Calibrated industrial stereo/multi-view cameras or structured-light 3D scanner |
| **UI & Reporting** | Streamlit, Pandas, Matplotlib | Streamlit / Industrial HMI + 3D WebGL viewer + SQL/JSON traceability store |

---

## 14. Limitations

- **Single-View 2D Blind Spots**: Cannot measure $Z$ depth or hidden-side fasteners.
- **Reflective Bare Metal**: Laser/structured-light scanners can suffer dropout on mirror-like bolt heads without diffuse/polarized lighting.
- **Compute Latency**: Dense point-cloud FPFH + multi-component ICP requires GPU or C++ acceleration for real-time inline cycle times.

---

## 15. Future Enhancements

1. Multi-camera / turntable view synthesis to eliminate `OCCLUDED_IN_CAD_VIEW` blind spots.
2. Automated GD&T (Geometric Dimensioning & Tolerancing) datum alignment directly from STEP PMI annotations.
3. Statistical Process Control (SPC) trend dashboards tracking dimensional drift across production batches.

---

## 16. Conclusion

The proposed Problem 2 architecture cleanly builds upon VisionInspect AI's modular design by replacing 2D pixel-space registration and heuristic fastener cues with calibrated 3D sensing, CAD B-rep/mesh ingestion, rigid $SE(3)$ registration, and uncertainty-aware tolerance evaluation.
