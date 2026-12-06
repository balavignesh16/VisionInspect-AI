# VisionInspect AI — Phase 0: Computer Vision Strategy & Feasibility

This document evaluates candidate computer vision approaches for CAD-to-real component presence inspection based on the empirical findings in [DATASET_AUDIT.md](file:///D:/VisionInspect-AI/docs/DATASET_AUDIT.md) and recommends a Phase 1 architecture.

---

## 1. Key Challenges Observed in This Dataset

1. **Cross-Domain Appearance Gap**: CAD renderings (`FG_00.png`) are synthetic matte colors on pure black, whereas real photos (`BG_00*.png`) are gray painted metal with specular reflections, shadows, and cluttered indoor backgrounds.
2. **2D Occlusion of 3D Components**: Several JSON-listed components have `0` pixels in `Mask_00_00.bmp` (3 in TestCase1, 10 in TestCase2), and others are only visible as 18–150 px slivers behind plates or box walls. A `0`-pixel component in the 2D mask **cannot** be verified from that single view and must be reported as `OCCLUDED_IN_CAD_VIEW` rather than `MISSING`.
3. **3D Parallax Across Depth Planes**: In TestCase1, front-face bolts, the inner-right bolt, and side-protruding nuts lie on different 3D planes. A single global planar homography cannot align all depth planes simultaneously.
4. **Small-Object Fasteners**: Washers, nuts, and bolts occupy `0.0001%`–`0.26%` of the image, and in TestCase1 `BG_00.png` both the plate and fasteners are gray metal, reducing color contrast.

---

## 2. Technical Feasibility Analysis

### A. CAD-to-Real Image Registration
- **Raw Intensity Feature Matching (SIFT / ORB / AKAZE on RGB/Grayscale)**:
  - *Feasibility*: Low-to-Moderate on its own. Synthetic CAD textures lack the micro-scratches and specularities of real metal, and cluttered backgrounds in `BG_00*.png` generate many distractor keypoints.
  - *Mitigation*: Restrict CAD keypoints to the foreground silhouette (`stencil_map > 0`) and extract structural features from **edge/gradient maps** (Canny / Sobel magnitude) or **LBP/gradient-orientation descriptors**.
- **Silhouette & Contour-Based Alignment (Chamfer / Distance Transform + ECC)**:
  - *Feasibility*: High for coarse alignment. The CAD assembly has a crisp outer silhouette (`stencil_map > 0`) and strong internal structural edges (box rim, vertical slots in TestCase1, rectangular side cover in TestCase2).
  - *Limitation*: Needs background suppression or multi-scale search so background edges (tablecloth pattern, cushion) do not trap the optimizer.

### B. Homography vs. Affine Transformations
- **Global Affine (6 DOF)**: Captures translation, rotation, scale, and shear. Very stable when initial pose is close (as in TestCase1/2) and less prone to degenerate warps than homography when keypoints cluster on one face.
- **Global Homography (8 DOF)**: Exact for a single planar surface (e.g., TestCase1 front plate, TestCase2 side cover) under perspective tilt, estimated robustly via RANSAC/MAGSAC (`cv2.findHomography(..., cv2.USAC_MAGSAC)`).
- **Limitation**: Both are global 2D models and will leave residual misalignment (`5–25 px`) on out-of-plane components (e.g., inner-right bolt in TestCase1, left-edge bolts in TestCase2). Therefore, global registration must be paired with **local ROI search/refinement** around each component's projected location.

### C. Component-Level Presence Verification
- **Direct Pixel / Color Differencing**: *Not feasible* due to CAD-to-real color and lighting differences.
- **Structural / Gradient Similarity in Local ROI (NCC on Gradient Magnitude, Edge IoU, HOG/SSIM)**:
  - *Feasibility*: High. A present hex bolt + washer produces strong circular/hexagonal gradient rings and shadow contrast against the flat plate, whereas an absent bolt (e.g., top-right in `TestCase1/BG_00_TestImage.png` or top two holes in `TestCase2/BG_00.png`) either appears flat/uniform or shows a smooth circular recess without the raised hex head.
- **Local Background-vs-Component Contrast**: Comparing the candidate component patch against an immediately surrounding annular ring on the parent plate (`box` or `Side cover-1`) normalizes for global lighting and paint color.

### D. Small-Object Detection (Nuts, Bolts, Washers)
- **Connected-Component Splitting of Masks**: Because some stencil IDs span multiple disconnected fragments or tiny edge slivers, Phase 1 should filter/group by connected components (`cv2.connectedComponentsWithStats`) and enforce a minimum visible pixel threshold (e.g., `< 150 px` flagged as `INSUFFICIENT_VISIBILITY` instead of making brittle presence calls).
- **Circle / Hexagon & Edge-Density Primitives**: Hough circles / radial gradient symmetry within the padded ROI around each projected fastener center are effective for washers and bolts when scale is known from the registered CAD mask.

### E. Confidence Estimation & FP/FN Reduction
- **Multi-Cue Confidence Score** `[0.0, 1.0]` combining:
  1. Registration quality (inlier ratio / edge alignment score).
  2. Local gradient/edge correlation between CAD component patch and real ROI (after small local shift search `±δ` to absorb 3D parallax).
  3. Local foreground-to-surroundings texture/contrast ratio (distinguishes flat patched holes from raised 3D fasteners).
- **Three-State Decision Output**: `PRESENT`, `ABSENT`, or `UNCERTAIN / OCCLUDED` (never force a binary decision on occluded or sub-threshold `< 150 px` components).
- **FP/FN Reduction**:
  - *False Positives (calling an absent bolt present)*: Reduced by checking radial/hexagonal edge structure rather than raw intensity, preventing shadows or empty bolt holes from scoring high.
  - *False Negatives (calling a present bolt absent)*: Reduced by local `±δ` translation search per component ROI to tolerate minor homography error or 3D parallax, and by using gradient orientation instead of brightness.

---

## 3. Recommended Phase 1 Algorithm

1. **Visibility Triage (CAD Mask Pre-filter)**:
   - Extract the active stencil channel (`R` / index `2`).
   - Mark any JSON component with `0` pixels as `OCCLUDED_IN_CAD_VIEW`, and components below a minimum area/dimension threshold (e.g., `< 150 px`) as `LOW_VISIBILITY`.
2. **Coarse-to-Fine Cross-Domain Registration**:
   - **Stage 1 (Coarse)**: Edge/gradient-based multi-scale template or chamfer alignment using the CAD silhouette (`stencil_map > 0`) to localize the assembly in `BG_00*.png`.
   - **Stage 2 (Fine)**: Extract gradient-domain keypoints/edges within the dominant planar face mask (`box` in TestCase1, `Side cover-1` in TestCase2) and fit a RANSAC/MAGSAC homography (`cv2.USAC_MAGSAC`), with affine fallback if inliers are low.
3. **ROI Projection & Local Parallax Refinement**:
   - Warp each visible component's binary mask into the real image frame and extract a padded ROI.
   - Perform a bounded local template/gradient-correlation search (`±15–25 px`) to compensate for out-of-plane parallax.
4. **Multi-Cue Presence Scoring & Reporting**:
   - Compute local gradient-magnitude NCC, edge-overlap ratio, and center-vs-annulus contrast for each component.
   - Output per-component status (`PRESENT`, `ABSENT`, `OCCLUDED_IN_CAD_VIEW`, `LOW_VISIBILITY`, `UNCERTAIN`), calibrated confidence `[0, 1]`, and annotated visual overlays for human review.
