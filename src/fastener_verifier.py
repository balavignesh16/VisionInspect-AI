"""Component- and fastener-specific verification for VisionInspect AI Phase 2.

Distinguishes installed fasteners, missing fasteners, empty circular holes,
and uncertain observations using internal structural evidence, radial/angular
gradient distribution, contour geometry, and connected-component localization.

Note: Heuristic scores produced here are normalized multi-cue evidence scores
in [0.0, 1.0], NOT calibrated statistical probabilities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from src.registration import compute_gradient_map
from src.roi_extractor import ComponentROI
from src.washer_verifier import WasherConfig, WasherEvidence, verify_washer_component


@dataclass(frozen=True)
class FastenerConfig:
    """Configurable thresholds for Phase 2 component-specific verification."""

    present_threshold: float = 0.52
    absent_threshold: float = 0.34
    hole_core_edge_min: float = 0.015
    max_parallax_shift_px: int = 12
    min_fragment_area_px: int = 80


@dataclass(frozen=True)
class FastenerEvidence:
    """Structured multi-cue measurements for a single component."""

    category: str
    primary_fragment_area_px: int
    primary_bbox_xywh: tuple[int, int, int, int]
    gradient_ncc: float
    edge_recall: float
    gradient_ssim: float
    inner_core_edge_density: float
    outer_rim_edge_density: float
    core_to_rim_ratio: float
    center_laplacian_energy: float
    hough_circle_found: bool
    hex_contour_score: float
    ring_contrast_score: float
    empty_hole_likely: bool
    best_parallax_shift_xy: tuple[int, int]
    alpha_non_opaque_fraction: float


@dataclass(frozen=True)
class Phase2ComponentResult:
    """Phase 2 verification outcome with separated score and evidence quality."""

    stencil_value: int
    name: str
    node_id: int
    category: str
    pixel_area: int
    status: str
    heuristic_score: float | None
    evidence_quality: float | None
    cad_bbox_xywh: tuple[int, int, int, int] | None
    projected_bbox_xywh: tuple[int, int, int, int] | None
    evidence: FastenerEvidence | WasherEvidence | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to JSON-compatible dictionary."""
        return asdict(self)


def classify_component_category(name: str, pixel_area: int) -> str:
    """Map component name and CAD pixel area to a modular verification strategy."""
    low = name.lower()
    if "washer" in low:
        return "WASHER"
    if "bolt" in low:
        return "BOLT"
    if "nut" in low:
        return "NUT"
    if "box" in low or "cover" in low or "plate" in low or pixel_area >= 100_000:
        return "PLATE"
    return "OTHER"


def _extract_primary_fragment(
    binary_mask: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int], int]:
    """Select the largest connected component to avoid multi-fragment bbox sprawl."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        ys, xs = np.where(binary_mask > 0)
        if ys.size == 0:
            return binary_mask, (0, 0, 1, 1), 0
        x0, y0 = int(xs.min()), int(ys.min())
        x1, y1 = int(xs.max()), int(ys.max())
        return binary_mask, (x0, y0, x1 - x0 + 1, y1 - y0 + 1), int(ys.size)

    # Label 0 is background; pick largest foreground component
    fg_areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(fg_areas)) + 1
    frag_mask = np.where(labels == best_idx, 255, 0).astype(np.uint8)
    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    w = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    h = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
    area = int(stats[best_idx, cv2.CC_STAT_AREA])
    return frag_mask, (x, y, w, h), area


def _bounded_parallax_shift(
    real_grad: np.ndarray,
    cad_grad_patch: np.ndarray,
    bbox_xywh: tuple[int, int, int, int],
    max_shift_px: int,
) -> tuple[int, int]:
    """Find bounded local (dx, dy) shift maximizing gradient correlation."""
    px, py, pw, ph = bbox_xywh
    img_h, img_w = real_grad.shape[:2]
    if pw >= img_w - 8 or ph >= img_h - 8 or pw < 8 or ph < 8:
        return 0, 0
    if float(np.std(cad_grad_patch)) < 1e-3:
        return 0, 0

    x0 = max(0, px - max_shift_px)
    y0 = max(0, py - max_shift_px)
    x1 = min(img_w, px + pw + max_shift_px)
    y1 = min(img_h, py + ph + max_shift_px)
    win = real_grad[y0:y1, x0:x1]
    if win.shape[0] < ph or win.shape[1] < pw:
        return 0, 0

    res = cv2.matchTemplate(win, cad_grad_patch, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if not np.isfinite(max_val):
        return 0, 0
    return int((x0 + max_loc[0]) - px), int((y0 + max_loc[1]) - py)


def _detect_hough_circle(gray_roi: np.ndarray, expected_diameter: float) -> bool:
    """Check if HoughCircles detects a circular boundary matching expected fastener scale."""
    if min(gray_roi.shape[:2]) < 24 or expected_diameter < 16:
        return False
    blurred = cv2.GaussianBlur(gray_roi, (5, 5), 1.2)
    min_r = max(6, int(round(expected_diameter * 0.25)))
    max_r = max(min_r + 4, int(round(expected_diameter * 0.75)))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(10, min_r),
        param1=90,
        param2=22,
        minRadius=min_r,
        maxRadius=max_r,
    )
    return circles is not None and len(circles[0]) > 0


def _hex_contour_score(edges_patch: np.ndarray, mask_patch: np.ndarray) -> float:
    """Measure presence of polygonal/hexagonal contours inside the fastener patch."""
    masked_edges = edges_patch & mask_patch
    contours, _ = cv2.findContours(masked_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    best = 0.0
    patch_area = max(1, int(np.count_nonzero(mask_patch)))
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.05 * patch_area:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri < 10:
            continue
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        v = len(approx)
        if 5 <= v <= 8:
            best = max(best, 1.0)
        elif 4 <= v <= 10:
            best = max(best, 0.6)
    return best


def _compute_common_cues(
    cad_grad_patch: np.ndarray,
    real_grad_patch: np.ndarray,
    cad_edges_patch: np.ndarray,
    real_edges_patch: np.ndarray,
    real_edges_dil_patch: np.ndarray,
    mask_patch: np.ndarray,
) -> tuple[float, float, float]:
    """Return (gradient_ncc, edge_recall, gradient_ssim) inside mask_patch."""
    fg = mask_patch > 0
    if int(np.sum(fg)) < 10:
        return 0.0, 0.0, 0.0

    a = cad_grad_patch[fg].astype(np.float32)
    b = real_grad_patch[fg].astype(np.float32)
    sa, sb = float(np.std(a)), float(np.std(b))
    grad_ncc = (
        float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))
        if (sa > 1e-6 and sb > 1e-6)
        else 0.0
    )

    cad_edge_pts = (cad_edges_patch > 0) & fg
    cad_cnt = int(np.sum(cad_edge_pts))
    edge_recall = (
        float(np.sum((real_edges_dil_patch > 0) & cad_edge_pts) / cad_cnt)
        if cad_cnt > 0
        else 0.0
    )

    c2 = (0.03 * 255.0) ** 2
    cov = float(np.mean((a - np.mean(a)) * (b - np.mean(b))))
    denom = sa * sa + sb * sb + c2
    grad_ssim = float((2.0 * cov + c2) / denom) if denom > 1e-6 else 0.0
    return grad_ncc, edge_recall, grad_ssim


def verify_components_phase2(
    warped_cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    rois: list[ComponentROI],
    registration_success: bool,
    registration_grad_ncc: float = 0.0,
    non_opaque_alpha_mask: np.ndarray | None = None,
    config: FastenerConfig | None = None,
    washer_config: WasherConfig | None = None,
) -> list[Phase2ComponentResult]:
    """Run component-specific Phase 2 verification across all ROIs."""
    cfg = config or FastenerConfig()

    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    cad_gray = cv2.cvtColor(warped_cad_bgr, cv2.COLOR_BGR2GRAY)

    real_grad = compute_gradient_map(real_gray, blur_sigma=0.8)
    cad_grad = compute_gradient_map(cad_gray, blur_sigma=0.8)
    real_edges = cv2.Canny(real_gray, 45, 135)
    cad_edges = cv2.Canny(cad_gray, 40, 120)
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    real_edges_dil = cv2.dilate(real_edges, dil_kernel)
    laplacian = np.abs(cv2.Laplacian(real_gray, cv2.CV_32F, ksize=3))

    h_img, w_img = real_gray.shape[:2]
    results: list[Phase2ComponentResult] = []

    for roi in rois:
        category = classify_component_category(roi.name, roi.pixel_area)

        if roi.visibility_status == "OCCLUDED_IN_CAD_VIEW":
            results.append(
                Phase2ComponentResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    category=category,
                    pixel_area=0,
                    status="OCCLUDED_IN_CAD_VIEW",
                    heuristic_score=None,
                    evidence_quality=0.0,
                    cad_bbox_xywh=None,
                    projected_bbox_xywh=None,
                    evidence=None,
                    reason="Zero pixels in CAD segmentation mask.",
                )
            )
            continue

        if roi.visibility_status == "LOW_VISIBILITY":
            results.append(
                Phase2ComponentResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    category=category,
                    pixel_area=roi.pixel_area,
                    status="LOW_VISIBILITY",
                    heuristic_score=None,
                    evidence_quality=0.1,
                    cad_bbox_xywh=roi.cad_bbox_xywh,
                    projected_bbox_xywh=roi.projected_bbox_xywh,
                    evidence=None,
                    reason=f"CAD area ({roi.pixel_area} px) below minimum visibility threshold.",
                )
            )
            continue

        if not registration_success or roi.projected_binary_mask is None:
            results.append(
                Phase2ComponentResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    category=category,
                    pixel_area=roi.pixel_area,
                    status="UNCERTAIN",
                    heuristic_score=None,
                    evidence_quality=0.0,
                    cad_bbox_xywh=roi.cad_bbox_xywh,
                    projected_bbox_xywh=roi.projected_bbox_xywh,
                    evidence=None,
                    reason="Registration failed; cannot classify component as ABSENT.",
                )
            )
            continue

        if category == "WASHER":
            w_status, w_score, w_qual, w_bbox, w_ev, w_reason = verify_washer_component(
                cad_grad=cad_grad,
                real_grad=real_grad,
                real_gray=real_gray,
                real_edges=real_edges,
                real_edges_dil=real_edges_dil,
                projected_binary_mask=roi.projected_binary_mask,
                registration_grad_ncc=registration_grad_ncc,
                non_opaque_alpha_mask=non_opaque_alpha_mask,
                config=washer_config,
            )
            results.append(
                Phase2ComponentResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    category=category,
                    pixel_area=roi.pixel_area,
                    status=w_status,
                    heuristic_score=w_score,
                    evidence_quality=w_qual,
                    cad_bbox_xywh=roi.cad_bbox_xywh,
                    projected_bbox_xywh=w_bbox,
                    evidence=w_ev,
                    reason=w_reason,
                )
            )
            continue

        # Isolate primary connected component to avoid multi-fragment bbox dilution
        frag_mask_full, (px, py, pw, ph), frag_area = _extract_primary_fragment(
            roi.projected_binary_mask
        )
        if frag_area < cfg.min_fragment_area_px or pw < 6 or ph < 6:
            results.append(
                Phase2ComponentResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    category=category,
                    pixel_area=roi.pixel_area,
                    status="LOW_VISIBILITY",
                    heuristic_score=None,
                    evidence_quality=0.15,
                    cad_bbox_xywh=roi.cad_bbox_xywh,
                    projected_bbox_xywh=(px, py, pw, ph),
                    evidence=None,
                    reason=f"Primary connected fragment ({frag_area} px) too small for reliable inspection.",
                )
            )
            continue

        cad_grad_patch = cad_grad[py : py + ph, px : px + pw]
        frag_patch = frag_mask_full[py : py + ph, px : px + pw]

        dx, dy = _bounded_parallax_shift(
            real_grad, cad_grad_patch, (px, py, pw, ph), cfg.max_parallax_shift_px
        )
        sx = int(np.clip(px + dx, 0, max(0, w_img - pw)))
        sy = int(np.clip(py + dy, 0, max(0, h_img - ph)))

        real_grad_patch = real_grad[sy : sy + ph, sx : sx + pw]
        real_gray_patch = real_gray[sy : sy + ph, sx : sx + pw]
        real_edges_patch = real_edges[sy : sy + ph, sx : sx + pw]
        real_edges_dil_patch = real_edges_dil[sy : sy + ph, sx : sx + pw]
        cad_edges_patch = cad_edges[py : py + ph, px : px + pw]
        lap_patch = laplacian[sy : sy + ph, sx : sx + pw]

        grad_ncc, edge_recall, grad_ssim = _compute_common_cues(
            cad_grad_patch,
            real_grad_patch,
            cad_edges_patch,
            real_edges_patch,
            real_edges_dil_patch,
            frag_patch,
        )

        # Compute inner core vs outer rim structural evidence
        dist_tf = cv2.distanceTransform(frag_patch, cv2.DIST_L2, 5)
        max_dist = max(1.0, float(dist_tf.max()))
        core_mask = (dist_tf >= 0.45 * max_dist) & (frag_patch > 0)
        rim_mask = (dist_tf > 0) & (~core_mask) & (frag_patch > 0)

        core_cnt = int(np.sum(core_mask))
        rim_cnt = int(np.sum(rim_mask))
        core_edge_den = (
            float(np.sum((real_edges_patch > 0) & core_mask) / core_cnt)
            if core_cnt > 0
            else 0.0
        )
        rim_edge_den = (
            float(np.sum((real_edges_patch > 0) & rim_mask) / rim_cnt)
            if rim_cnt > 0
            else 0.0
        )
        core_to_rim = float(core_edge_den / max(0.01, rim_edge_den))
        center_lap = (
            float(np.mean(lap_patch[core_mask]))
            if core_cnt > 0
            else float(np.mean(lap_patch[frag_patch > 0]))
        )

        # Hough circle & hexagonal contour on padded local window
        pad = 16
        rx0, ry0 = max(0, sx - pad), max(0, sy - pad)
        rx1, ry1 = min(w_img, sx + pw + pad), min(h_img, sy + ph + pad)
        hough_found = (
            _detect_hough_circle(real_gray[ry0:ry1, rx0:rx1], float(min(pw, ph)))
            if category in ("BOLT", "NUT", "WASHER")
            else False
        )
        hex_score = (
            _hex_contour_score(real_edges_patch, frag_patch)
            if category in ("BOLT", "NUT")
            else 0.0
        )

        # Annular ring contrast vs surrounding plate
        ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        surr_mask = (cv2.dilate(frag_patch, ring_k) > 0) & (frag_patch == 0)
        fg_std = float(np.std(real_gray_patch[frag_patch > 0].astype(np.float32)))
        bg_std = (
            float(np.std(real_gray_patch[surr_mask].astype(np.float32)))
            if int(np.sum(surr_mask)) >= 20
            else fg_std
        )
        ring_contrast = float(fg_std / max(3.0, bg_std))

        alpha_frac = 0.0
        if non_opaque_alpha_mask is not None:
            alpha_patch = non_opaque_alpha_mask[sy : sy + ph, sx : sx + pw]
            alpha_frac = float(np.sum(alpha_patch & (frag_patch > 0)) / max(1, int(np.sum(frag_patch > 0))))

        # Normalized component cues in [0, 1]
        s_grad = float(np.clip((grad_ncc + 0.10) / 0.70, 0.0, 1.0))
        s_edge = float(np.clip(edge_recall, 0.0, 1.0))
        s_ssim = float(np.clip((grad_ssim + 0.10) / 0.70, 0.0, 1.0))
        s_core_edge = float(np.clip(core_edge_den / 0.06, 0.0, 1.0))
        s_core_lap = float(np.clip(center_lap / 14.0, 0.0, 1.0))
        s_contrast = float(np.clip(ring_contrast / 1.40, 0.0, 1.0))

        # Empty circular hole check for bolts & nuts:
        # Rim has circular edge or Hough circle, but inner core is smooth/empty
        empty_hole_likely = False
        if category in ("BOLT", "NUT") and core_cnt >= 25:
            if core_edge_den < cfg.hole_core_edge_min and center_lap < 8.0:
                empty_hole_likely = True

        # Modular category-specific scoring
        if category == "PLATE":
            score = 0.45 * s_grad + 0.30 * s_edge + 0.25 * s_ssim
        elif category in ("BOLT", "NUT"):
            internal_evidence = 0.50 * s_core_edge + 0.35 * s_core_lap + 0.15 * hex_score
            boundary_evidence = 0.50 * s_grad + 0.35 * s_edge + 0.15 * (1.0 if hough_found else 0.0)
            score = 0.50 * internal_evidence + 0.35 * boundary_evidence + 0.15 * s_contrast
            if empty_hole_likely:
                score = min(score, 0.28)
        elif category == "WASHER":
            score = 0.35 * s_grad + 0.35 * s_edge + 0.20 * s_contrast + 0.10 * s_ssim
        else:
            score = 0.35 * s_grad + 0.30 * s_edge + 0.20 * s_contrast + 0.15 * s_ssim

        # Separate evidence quality (reliability of observation)
        area_factor = float(np.clip(frag_area / 1000.0, 0.2, 1.0))
        reg_factor = float(np.clip(registration_grad_ncc / 0.50, 0.3, 1.0))
        evidence_quality = round(0.5 * area_factor + 0.5 * reg_factor, 4)

        if empty_hole_likely:
            status = "ABSENT"
            reason = (
                f"Empty hole signature detected (core_edge={core_edge_den:.3f}, "
                f"core_lap={center_lap:.1f}, rim_edge={rim_edge_den:.3f})."
            )
        elif score >= cfg.present_threshold:
            status = "PRESENT"
            reason = f"{category} heuristic score {score:.3f} >= {cfg.present_threshold:.2f}."
        elif score <= cfg.absent_threshold:
            status = "ABSENT"
            reason = f"{category} heuristic score {score:.3f} <= {cfg.absent_threshold:.2f}."
        else:
            status = "UNCERTAIN"
            reason = (
                f"{category} heuristic score {score:.3f} in uncertain band "
                f"({cfg.absent_threshold:.2f}, {cfg.present_threshold:.2f})."
            )

        evidence = FastenerEvidence(
            category=category,
            primary_fragment_area_px=frag_area,
            primary_bbox_xywh=(sx, sy, pw, ph),
            gradient_ncc=round(grad_ncc, 4),
            edge_recall=round(edge_recall, 4),
            gradient_ssim=round(grad_ssim, 4),
            inner_core_edge_density=round(core_edge_den, 4),
            outer_rim_edge_density=round(rim_edge_den, 4),
            core_to_rim_ratio=round(core_to_rim, 4),
            center_laplacian_energy=round(center_lap, 4),
            hough_circle_found=hough_found,
            hex_contour_score=round(hex_score, 4),
            ring_contrast_score=round(ring_contrast, 4),
            empty_hole_likely=empty_hole_likely,
            best_parallax_shift_xy=(dx, dy),
            alpha_non_opaque_fraction=round(alpha_frac, 4),
        )

        results.append(
            Phase2ComponentResult(
                stencil_value=roi.stencil_value,
                name=roi.name,
                node_id=roi.node_id,
                category=category,
                pixel_area=roi.pixel_area,
                status=status,
                heuristic_score=round(score, 4),
                evidence_quality=evidence_quality,
                cad_bbox_xywh=roi.cad_bbox_xywh,
                projected_bbox_xywh=(sx, sy, pw, ph),
                evidence=evidence,
                reason=reason,
            )
        )

    return results
