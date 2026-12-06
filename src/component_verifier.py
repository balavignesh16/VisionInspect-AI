"""Multi-cue component presence verification for VisionInspect AI Phase 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from src.registration import compute_gradient_map
from src.roi_extractor import ComponentROI

VALID_STATUSES = (
    "PRESENT",
    "ABSENT",
    "UNCERTAIN",
    "OCCLUDED_IN_CAD_VIEW",
    "LOW_VISIBILITY",
)


@dataclass(frozen=True)
class VerificationCues:
    """Interpretable multi-cue measurements for one component ROI."""

    gradient_ncc: float
    edge_recall: float
    real_edge_density: float
    cad_edge_density: float
    local_contrast_ratio: float
    template_similarity: float
    gradient_ssim: float
    best_parallax_shift_xy: tuple[int, int]
    alpha_non_opaque_fraction: float


@dataclass(frozen=True)
class ComponentVerificationResult:
    """Verification outcome and supporting evidence for a single component."""

    stencil_value: int
    name: str
    node_id: int
    pixel_area: int
    status: str
    presence_score: float | None
    cad_bbox_xywh: tuple[int, int, int, int] | None
    projected_bbox_xywh: tuple[int, int, int, int] | None
    cues: VerificationCues | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification result to a JSON-compatible dictionary."""
        return asdict(self)


def _compute_gradient_ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Compute masked contrast+structure similarity on gradient magnitude patches."""
    valid = mask > 0
    if int(np.sum(valid)) < 16:
        return 0.0
    fa = a[valid].astype(np.float32)
    fb = b[valid].astype(np.float32)
    sa = float(np.std(fa))
    sb = float(np.std(fb))
    c2 = (0.03 * 255.0) ** 2
    cov = float(np.mean((fa - np.mean(fa)) * (fb - np.mean(fb))))
    denom = (sa * sa + sb * sb + c2)
    if denom < 1e-6:
        return 0.0
    return float((2.0 * cov + c2) / denom)


def _find_best_parallax_shift(
    real_grad_roi: np.ndarray,
    cad_grad_patch: np.ndarray,
    cad_mask_patch: np.ndarray,
    proj_bbox_in_roi: tuple[int, int, int, int],
    max_shift_px: int = 12,
) -> tuple[int, int, float]:
    """Find bounded local (dx, dy) shift within +/-max_shift_px maximizing gradient correlation."""
    px, py, pw, ph = proj_bbox_in_roi
    rh, rw = real_grad_roi.shape[:2]

    # Skip template search if patch is nearly as large as ROI (e.g. main box)
    if pw >= rw - 4 or ph >= rh - 4 or pw < 8 or ph < 8:
        return 0, 0, 0.0

    if float(np.std(cad_grad_patch)) < 1e-3:
        return 0, 0, 0.0

    # Restrict search window to +/-max_shift_px around projected location
    x0 = max(0, px - max_shift_px)
    y0 = max(0, py - max_shift_px)
    x1 = min(rw, px + pw + max_shift_px)
    y1 = min(rh, py + ph + max_shift_px)
    search_win = real_grad_roi[y0:y1, x0:x1]
    if search_win.shape[0] < ph or search_win.shape[1] < pw:
        return 0, 0, 0.0

    res = cv2.matchTemplate(search_win, cad_grad_patch, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if not np.isfinite(max_val):
        return 0, 0, 0.0

    dx = int((x0 + max_loc[0]) - px)
    dy = int((y0 + max_loc[1]) - py)
    return dx, dy, float(max_val)


def verify_components(
    warped_cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    rois: list[ComponentROI],
    registration_success: bool,
    non_opaque_alpha_mask: np.ndarray | None = None,
    present_threshold: float = 0.50,
    absent_threshold: float = 0.30,
) -> list[ComponentVerificationResult]:
    """Verify each component using multiple gradient, edge, contrast, and structural cues.

    Scoring formula (when inspectable & registered):
        s_grad     = clip((gradient_ncc + 0.10) / 0.70, 0, 1)
        s_edge     = clip(edge_recall, 0, 1)
        s_density  = clip(real_edge_density / max(0.02, 0.50 * cad_edge_density), 0, 1)
        s_contrast = clip(local_contrast_ratio / 1.50, 0, 1)
        s_ssim     = clip((gradient_ssim + 0.10) / 0.70, 0, 1)
        presence_score = 0.30*s_grad + 0.25*s_edge + 0.20*s_density + 0.15*s_contrast + 0.10*s_ssim
    """
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    cad_gray = cv2.cvtColor(warped_cad_bgr, cv2.COLOR_BGR2GRAY)

    real_grad = compute_gradient_map(real_gray, blur_sigma=0.8)
    cad_grad = compute_gradient_map(cad_gray, blur_sigma=0.8)
    real_edges = cv2.Canny(real_gray, 45, 135)
    cad_edges = cv2.Canny(cad_gray, 40, 120)
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    real_edges_dil = cv2.dilate(real_edges, dil_kernel)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    results: list[ComponentVerificationResult] = []

    for roi in rois:
        if roi.visibility_status == "OCCLUDED_IN_CAD_VIEW":
            results.append(
                ComponentVerificationResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    pixel_area=0,
                    status="OCCLUDED_IN_CAD_VIEW",
                    presence_score=None,
                    cad_bbox_xywh=None,
                    projected_bbox_xywh=None,
                    cues=None,
                    reason="Zero pixels in CAD segmentation mask.",
                )
            )
            continue

        if roi.visibility_status == "LOW_VISIBILITY":
            results.append(
                ComponentVerificationResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    pixel_area=roi.pixel_area,
                    status="LOW_VISIBILITY",
                    presence_score=None,
                    cad_bbox_xywh=roi.cad_bbox_xywh,
                    projected_bbox_xywh=roi.projected_bbox_xywh,
                    cues=None,
                    reason=f"CAD mask area ({roi.pixel_area} px) below minimum visibility threshold.",
                )
            )
            continue

        if (
            not registration_success
            or roi.projected_binary_mask is None
            or roi.projected_bbox_xywh is None
            or roi.expanded_bbox_xywh is None
        ):
            results.append(
                ComponentVerificationResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    pixel_area=roi.pixel_area,
                    status="UNCERTAIN",
                    presence_score=None,
                    cad_bbox_xywh=roi.cad_bbox_xywh,
                    projected_bbox_xywh=roi.projected_bbox_xywh,
                    cues=None,
                    reason="Registration failed or projected ROI unavailable; cannot classify as ABSENT.",
                )
            )
            continue

        ex, ey, ew, eh = roi.expanded_bbox_xywh
        px, py, pw, ph = roi.projected_bbox_xywh

        real_grad_roi = real_grad[ey : ey + eh, ex : ex + ew]
        cad_grad_patch = cad_grad[py : py + ph, px : px + pw]
        cad_mask_patch = roi.projected_binary_mask[py : py + ph, px : px + pw]

        dx, dy, tm_score = _find_best_parallax_shift(
            real_grad_roi,
            cad_grad_patch,
            cad_mask_patch,
            (px - ex, py - ey, pw, ph),
        )

        # Clamp shifted patch coordinates inside image bounds
        h_img, w_img = real_gray.shape[:2]
        sx = int(np.clip(px + dx, 0, max(0, w_img - pw)))
        sy = int(np.clip(py + dy, 0, max(0, h_img - ph)))

        real_patch_grad = real_grad[sy : sy + ph, sx : sx + pw]
        real_patch_gray = real_gray[sy : sy + ph, sx : sx + pw]
        real_patch_edges = real_edges[sy : sy + ph, sx : sx + pw]
        real_patch_edges_dil = real_edges_dil[sy : sy + ph, sx : sx + pw]
        cad_patch_edges = cad_edges[py : py + ph, px : px + pw]

        fg = cad_mask_patch > 0
        fg_count = int(np.sum(fg))
        if fg_count < 10:
            results.append(
                ComponentVerificationResult(
                    stencil_value=roi.stencil_value,
                    name=roi.name,
                    node_id=roi.node_id,
                    pixel_area=roi.pixel_area,
                    status="UNCERTAIN",
                    presence_score=None,
                    cad_bbox_xywh=roi.cad_bbox_xywh,
                    projected_bbox_xywh=roi.projected_bbox_xywh,
                    cues=None,
                    reason="Projected mask collapsed to <10 pixels after warping.",
                )
            )
            continue

        # 1. Gradient NCC
        a = cad_grad_patch[fg].astype(np.float32)
        b = real_patch_grad[fg].astype(np.float32)
        sa, sb = float(np.std(a)), float(np.std(b))
        grad_ncc = (
            float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))
            if (sa > 1e-6 and sb > 1e-6)
            else 0.0
        )

        # 2. Contour/Edge Recall
        cad_edge_pts = (cad_patch_edges > 0) & fg
        cad_edge_count = int(np.sum(cad_edge_pts))
        edge_recall = (
            float(np.sum((real_patch_edges_dil > 0) & cad_edge_pts) / cad_edge_count)
            if cad_edge_count > 0
            else 0.0
        )

        # 3. Edge Density
        real_edge_density = float(np.sum((real_patch_edges > 0) & fg) / fg_count)
        cad_edge_density = float(cad_edge_count / fg_count)

        # 4. Local Contrast (internal std vs surrounding annulus std)
        dilated_mask = cv2.dilate(cad_mask_patch, ring_kernel) > 0
        annulus = dilated_mask & (~fg)
        std_in = float(np.std(real_patch_gray[fg].astype(np.float32)))
        std_out = (
            float(np.std(real_patch_gray[annulus].astype(np.float32)))
            if int(np.sum(annulus)) >= 20
            else std_in
        )
        local_contrast_ratio = float(std_in / max(3.0, std_out))

        # 5. Gradient SSIM
        grad_ssim = _compute_gradient_ssim(cad_grad_patch, real_patch_grad, cad_mask_patch)

        # 6. Alpha overlap check
        alpha_frac = 0.0
        if non_opaque_alpha_mask is not None:
            alpha_patch = non_opaque_alpha_mask[sy : sy + ph, sx : sx + pw]
            alpha_frac = float(np.sum(alpha_patch & fg) / fg_count)

        # Calibrated multi-cue score in [0, 1]
        s_grad = float(np.clip((grad_ncc + 0.10) / 0.70, 0.0, 1.0))
        s_edge = float(np.clip(edge_recall, 0.0, 1.0))
        s_density = float(
            np.clip(real_edge_density / max(0.02, 0.50 * cad_edge_density), 0.0, 1.0)
        )
        s_contrast = float(np.clip(local_contrast_ratio / 1.50, 0.0, 1.0))
        s_ssim = float(np.clip((grad_ssim + 0.10) / 0.70, 0.0, 1.0))

        # Large structural bodies (>=100k px) are mostly flat surfaces; rely on structural/edge alignment
        if roi.pixel_area >= 100_000:
            presence_score = float(
                0.45 * s_grad + 0.30 * s_edge + 0.25 * s_ssim
            )
        else:
            presence_score = float(
                0.30 * s_grad
                + 0.25 * s_edge
                + 0.20 * s_density
                + 0.15 * s_contrast
                + 0.10 * s_ssim
            )

        if presence_score >= present_threshold:
            status = "PRESENT"
            reason = f"Multi-cue score {presence_score:.3f} >= {present_threshold:.2f}."
        elif presence_score <= absent_threshold:
            status = "ABSENT"
            reason = f"Multi-cue score {presence_score:.3f} <= {absent_threshold:.2f}."
        else:
            status = "UNCERTAIN"
            reason = (
                f"Multi-cue score {presence_score:.3f} in uncertain band "
                f"({absent_threshold:.2f}, {present_threshold:.2f})."
            )

        cues = VerificationCues(
            gradient_ncc=round(grad_ncc, 4),
            edge_recall=round(edge_recall, 4),
            real_edge_density=round(real_edge_density, 4),
            cad_edge_density=round(cad_edge_density, 4),
            local_contrast_ratio=round(local_contrast_ratio, 4),
            template_similarity=round(tm_score, 4),
            gradient_ssim=round(grad_ssim, 4),
            best_parallax_shift_xy=(dx, dy),
            alpha_non_opaque_fraction=round(alpha_frac, 4),
        )

        results.append(
            ComponentVerificationResult(
                stencil_value=roi.stencil_value,
                name=roi.name,
                node_id=roi.node_id,
                pixel_area=roi.pixel_area,
                status=status,
                presence_score=round(presence_score, 4),
                cad_bbox_xywh=roi.cad_bbox_xywh,
                projected_bbox_xywh=(sx, sy, pw, ph),
                cues=cues,
                reason=reason,
            )
        )

    return results
