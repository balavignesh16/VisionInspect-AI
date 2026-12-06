"""CAD-to-real image registration for VisionInspect AI Phase 1."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlphaCompositingInfo:
    """Summary of alpha channel handling for an input image."""

    has_alpha: bool
    non_opaque_pixels: int
    zero_alpha_pixels: int
    composited: bool
    non_opaque_mask: np.ndarray | None = None


@dataclass(frozen=True)
class RegistrationMetrics:
    """Quantitative quality metrics for CAD-to-real registration."""

    success: bool
    method_used: str
    transform_type: str
    working_size_wh: tuple[int, int]
    orb_good_matches: int
    orb_inliers: int
    inlier_ratio: float
    ecc_correlation: float
    gradient_ncc: float
    edge_overlap_score: float
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RegistrationResult:
    """Output of CAD-to-real registration including transform and diagnostics."""

    matrix_3x3: np.ndarray
    metrics: RegistrationMetrics
    overlay_image: np.ndarray
    difference_image: np.ndarray
    feature_match_image: np.ndarray


def composite_rgba_alpha_aware(
    image: np.ndarray,
    bg_color: tuple[int, int, int] = (128, 128, 128),
) -> tuple[np.ndarray, AlphaCompositingInfo]:
    """Convert an image to 3-channel BGR using alpha-aware compositing.

    Original RGBA arrays passed in are never mutated.
    """
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return bgr, AlphaCompositingInfo(
            has_alpha=False,
            non_opaque_pixels=0,
            zero_alpha_pixels=0,
            composited=False,
        )

    if image.shape[2] == 3:
        return image.copy(), AlphaCompositingInfo(
            has_alpha=False,
            non_opaque_pixels=0,
            zero_alpha_pixels=0,
            composited=False,
        )

    if image.shape[2] != 4:
        raise ValueError(f"Unsupported channel count: {image.shape}")

    alpha = image[:, :, 3]
    non_opaque_mask = alpha < 255
    non_opaque_count = int(np.sum(non_opaque_mask))
    zero_count = int(np.sum(alpha == 0))

    if non_opaque_count == 0:
        return image[:, :, :3].copy(), AlphaCompositingInfo(
            has_alpha=True,
            non_opaque_pixels=0,
            zero_alpha_pixels=0,
            composited=False,
        )

    bgr_f = image[:, :, :3].astype(np.float32)
    alpha_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
    bg_f = np.full_like(bgr_f, bg_color, dtype=np.float32)
    composited = np.clip(bgr_f * alpha_f + bg_f * (1.0 - alpha_f), 0, 255).astype(
        np.uint8
    )
    return composited, AlphaCompositingInfo(
        has_alpha=True,
        non_opaque_pixels=non_opaque_count,
        zero_alpha_pixels=zero_count,
        composited=True,
        non_opaque_mask=non_opaque_mask,
    )


def compute_gradient_map(gray: np.ndarray, blur_sigma: float = 1.0) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude (uint8) for cross-domain alignment."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    if blur_sigma > 0:
        mag = cv2.GaussianBlur(mag, (5, 5), blur_sigma)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _is_valid_transform(
    matrix: np.ndarray,
    src_wh: tuple[int, int],
    dst_wh: tuple[int, int],
) -> bool:
    """Check that a 3x3 homography/affine matrix is finite, non-singular, and sane."""
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return False
    if abs(float(matrix[2, 2])) < 1e-6:
        return False

    w, h = src_wh
    corners = np.array(
        [[[0.0, 0.0]], [[w - 1.0, 0.0]], [[w - 1.0, h - 1.0]], [[0.0, h - 1.0]]],
        dtype=np.float32,
    )
    warped = cv2.perspectiveTransform(corners, matrix)
    if not np.all(np.isfinite(warped)):
        return False

    # Verify projected area is positive and within reasonable scale bounds (0.2x to 5x)
    pts = warped.reshape(-1, 2)
    area = float(cv2.contourArea(pts))
    src_area = float(w * h)
    if area <= 0.15 * src_area or area >= 5.0 * src_area:
        return False

    # Reject extreme perspective folding (non-convex quad)
    if not cv2.isContourConvex(pts.astype(np.int32)):
        return False

    # Ensure transformed center stays near image bounds
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    dw, dh = dst_wh
    if not (-0.5 * dw <= cx <= 1.5 * dw and -0.5 * dh <= cy <= 1.5 * dh):
        return False
    return True


def _compute_alignment_scores(
    cad_grad: np.ndarray,
    real_grad: np.ndarray,
    cad_edges: np.ndarray,
    real_edges: np.ndarray,
    fg_mask: np.ndarray,
    matrix: np.ndarray,
) -> tuple[float, float]:
    """Compute gradient NCC and dilated edge overlap inside the warped CAD mask."""
    h, w = real_grad.shape[:2]
    warped_cad_grad = cv2.warpPerspective(cad_grad, matrix, (w, h))
    warped_fg = cv2.warpPerspective(
        fg_mask, matrix, (w, h), flags=cv2.INTER_NEAREST
    )
    warped_edges = cv2.warpPerspective(
        cad_edges, matrix, (w, h), flags=cv2.INTER_NEAREST
    )

    valid = warped_fg > 0
    if int(np.sum(valid)) < 100:
        return 0.0, 0.0

    a = warped_cad_grad[valid].astype(np.float32)
    b = real_grad[valid].astype(np.float32)
    a_std = float(np.std(a))
    b_std = float(np.std(b))
    if a_std < 1e-6 or b_std < 1e-6:
        grad_ncc = 0.0
    else:
        grad_ncc = float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (a_std * b_std))

    # Dilate real edges slightly (3 px) to measure structural edge overlap
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    real_edges_dil = cv2.dilate(real_edges, kernel)
    cad_edge_pts = warped_edges > 0
    edge_count = int(np.sum(cad_edge_pts))
    if edge_count == 0:
        edge_overlap = 0.0
    else:
        matched = int(np.sum((real_edges_dil > 0) & cad_edge_pts))
        edge_overlap = float(matched / edge_count)

    return grad_ncc, edge_overlap


def _try_orb_registration(
    cad_grad: np.ndarray,
    real_grad: np.ndarray,
    fg_mask: np.ndarray,
) -> tuple[np.ndarray | None, str, int, int, np.ndarray]:
    """Attempt ORB feature matching on gradient maps with RANSAC homography and affine fallback."""
    orb = cv2.ORB_create(nfeatures=3500)
    kp1, des1 = orb.detectAndCompute(cad_grad, fg_mask)
    kp2, des2 = orb.detectAndCompute(real_grad, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        empty_vis = np.hstack([
            cv2.cvtColor(cad_grad, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(real_grad, cv2.COLOR_GRAY2BGR),
        ])
        return None, "none", 0, 0, empty_vis

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good_matches = [
        m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance
    ]

    h, w = cad_grad.shape[:2]
    dh, dw = real_grad.shape[:2]

    if len(good_matches) < 6:
        vis = cv2.drawMatches(
            cad_grad, kp1, real_grad, kp2, good_matches[:50], None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        return None, "none", len(good_matches), 0, vis

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # Try RANSAC Homography first
    H, mask_h = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 6.0)
    if H is not None and mask_h is not None:
        inliers = int(mask_h.sum())
        if inliers >= 6 and _is_valid_transform(H, (w, h), (dw, dh)):
            inlier_matches = [m for m, flag in zip(good_matches, mask_h.ravel()) if flag]
            vis = cv2.drawMatches(
                cad_grad, kp1, real_grad, kp2, inlier_matches[:80], None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
            return H.astype(np.float64), "homography", len(good_matches), inliers, vis

    # Affine fallback
    M_aff, mask_a = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=6.0)
    if M_aff is not None and mask_a is not None:
        inliers = int(mask_a.sum())
        H_aff = np.vstack([M_aff, [0.0, 0.0, 1.0]]).astype(np.float64)
        if inliers >= 4 and _is_valid_transform(H_aff, (w, h), (dw, dh)):
            inlier_matches = [m for m, flag in zip(good_matches, mask_a.ravel()) if flag]
            vis = cv2.drawMatches(
                cad_grad, kp1, real_grad, kp2, inlier_matches[:80], None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
            return H_aff, "affine", len(good_matches), inliers, vis

    vis = cv2.drawMatches(
        cad_grad, kp1, real_grad, kp2, good_matches[:50], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return None, "none", len(good_matches), 0, vis


def _try_ecc_refinement(
    cad_grad: np.ndarray,
    real_grad: np.ndarray,
    fg_mask: np.ndarray,
    init_matrix: np.ndarray | None,
    motion_type: int,
) -> tuple[np.ndarray | None, float]:
    """Run ECC alignment on gradient magnitude images masked by CAD foreground."""
    h, w = real_grad.shape[:2]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-4)

    if motion_type == cv2.MOTION_HOMOGRAPHY:
        warp = (
            init_matrix.astype(np.float32).copy()
            if init_matrix is not None
            else np.eye(3, 3, dtype=np.float32)
        )
    else:
        if init_matrix is not None:
            warp = init_matrix[:2, :].astype(np.float32).copy()
        else:
            warp = np.eye(2, 3, dtype=np.float32)

    try:
        cc, warp_out = cv2.findTransformECC(
            cad_grad,
            real_grad,
            warp,
            motion_type,
            criteria,
            inputMask=fg_mask,
        )
        if motion_type == cv2.MOTION_HOMOGRAPHY:
            mat = warp_out.astype(np.float64)
        else:
            mat = np.vstack([warp_out.astype(np.float64), [0.0, 0.0, 1.0]])

        if _is_valid_transform(mat, (cad_grad.shape[1], cad_grad.shape[0]), (w, h)):
            return mat, float(cc)
        return None, 0.0
    except cv2.error:
        return None, 0.0


def register_cad_to_real(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    stencil_map: np.ndarray,
    working_max_width: int = 1000,
    min_gradient_ncc: float = 0.25,
) -> RegistrationResult:
    """Register CAD reference image to a real assembly photograph.

    Uses normalized working resolution, edge/gradient maps, ORB+RANSAC,
    affine fallback, and ECC refinement. Never hardcodes image dimensions.
    """
    cad_h, cad_w = cad_bgr.shape[:2]
    real_h, real_w = real_bgr.shape[:2]
    if stencil_map.shape[:2] != (cad_h, cad_w):
        raise ValueError(
            f"CAD shape {(cad_h, cad_w)} does not match stencil map {stencil_map.shape[:2]}"
        )

    scale_cad = min(1.0, working_max_width / float(cad_w))
    scale_real = min(1.0, working_max_width / float(real_w))
    cw_w, cw_h = max(1, int(round(cad_w * scale_cad))), max(1, int(round(cad_h * scale_cad)))
    rw_w, rw_h = max(1, int(round(real_w * scale_real))), max(1, int(round(real_h * scale_real)))

    cad_small = cv2.resize(cad_bgr, (cw_w, cw_h), interpolation=cv2.INTER_AREA)
    real_small = cv2.resize(real_bgr, (rw_w, rw_h), interpolation=cv2.INTER_AREA)
    fg_full = (stencil_map > 0).astype(np.uint8) * 255
    fg_small = cv2.resize(fg_full, (cw_w, cw_h), interpolation=cv2.INTER_NEAREST)

    cad_gray = cv2.cvtColor(cad_small, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(real_small, cv2.COLOR_BGR2GRAY)

    cad_grad = compute_gradient_map(cad_gray)
    real_grad = compute_gradient_map(real_gray)
    cad_edges = cv2.Canny(cad_gray, 40, 120) & fg_small
    real_edges = cv2.Canny(real_gray, 50, 150)

    orb_mat, orb_type, good_matches, inliers, match_vis = _try_orb_registration(
        cad_grad, real_grad, fg_small
    )

    candidates: list[tuple[str, str, np.ndarray, float]] = []
    if orb_mat is not None:
        candidates.append((f"orb_{orb_type}", orb_type, orb_mat, 0.0))
        ecc_h, cc_h = _try_ecc_refinement(
            cad_grad, real_grad, fg_small, orb_mat, cv2.MOTION_HOMOGRAPHY
        )
        if ecc_h is not None:
            candidates.append((f"orb_{orb_type}+ecc_homography", "homography", ecc_h, cc_h))

    # Direct ECC affine and homography from identity (critical when ORB fails cross-domain)
    ecc_aff_id, cc_aff_id = _try_ecc_refinement(
        cad_grad, real_grad, fg_small, None, cv2.MOTION_AFFINE
    )
    if ecc_aff_id is not None:
        candidates.append(("ecc_affine", "affine", ecc_aff_id, cc_aff_id))
        ecc_hom_from_aff, cc_hom_from_aff = _try_ecc_refinement(
            cad_grad, real_grad, fg_small, ecc_aff_id, cv2.MOTION_HOMOGRAPHY
        )
        if ecc_hom_from_aff is not None:
            candidates.append(("ecc_affine+ecc_homography", "homography", ecc_hom_from_aff, cc_hom_from_aff))

    best_score = -1.0
    best_entry: tuple[str, str, np.ndarray, float, float, float] | None = None

    for method_name, tf_type, mat, ecc_cc in candidates:
        grad_ncc, edge_ov = _compute_alignment_scores(
            cad_grad, real_grad, cad_edges, real_edges, fg_small, mat
        )
        combined = 0.65 * grad_ncc + 0.35 * edge_ov
        if combined > best_score:
            best_score = combined
            best_entry = (method_name, tf_type, mat, ecc_cc, grad_ncc, edge_ov)

    if best_entry is None:
        identity = np.eye(3, 3, dtype=np.float64)
        overlay = cv2.addWeighted(real_bgr, 0.65, cv2.resize(cad_bgr, (real_w, real_h)), 0.35, 0.0)
        diff = cv2.absdiff(real_bgr, cv2.resize(cad_bgr, (real_w, real_h)))
        metrics = RegistrationMetrics(
            success=False,
            method_used="failed",
            transform_type="none",
            working_size_wh=(rw_w, rw_h),
            orb_good_matches=good_matches,
            orb_inliers=inliers,
            inlier_ratio=round(inliers / good_matches, 4) if good_matches > 0 else 0.0,
            ecc_correlation=0.0,
            gradient_ncc=0.0,
            edge_overlap_score=0.0,
            failure_reason="No valid registration candidate converged.",
        )
        return RegistrationResult(identity, metrics, overlay, diff, match_vis)

    method_name, tf_type, mat_work, ecc_cc, grad_ncc, edge_ov = best_entry
    success = grad_ncc >= min_gradient_ncc
    failure_reason = (
        None
        if success
        else f"Gradient NCC ({grad_ncc:.3f}) below threshold ({min_gradient_ncc:.3f})."
    )

    # Scale working matrix back to full-resolution CAD -> full-resolution Real
    S_cad = np.diag([scale_cad, scale_cad, 1.0])
    S_real_inv = np.diag([1.0 / scale_real, 1.0 / scale_real, 1.0])
    mat_full = S_real_inv @ mat_work @ S_cad

    warped_cad_full = cv2.warpPerspective(cad_bgr, mat_full, (real_w, real_h))
    warped_fg_full = cv2.warpPerspective(
        fg_full, mat_full, (real_w, real_h), flags=cv2.INTER_NEAREST
    )

    # Overlay: highlight warped CAD edges in cyan on top of blended real image
    overlay = real_bgr.copy()
    fg_bool = warped_fg_full > 0
    blended = cv2.addWeighted(real_bgr, 0.55, warped_cad_full, 0.45, 0.0)
    overlay[fg_bool] = blended[fg_bool]
    warped_cad_edges = cv2.Canny(cv2.cvtColor(warped_cad_full, cv2.COLOR_BGR2GRAY), 40, 120) & warped_fg_full
    overlay[warped_cad_edges > 0] = (255, 255, 0)

    # Gradient-domain difference visualization (much more informative than raw RGB diff)
    full_cad_grad = compute_gradient_map(cv2.cvtColor(warped_cad_full, cv2.COLOR_BGR2GRAY))
    full_real_grad = compute_gradient_map(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY))
    diff_vis = np.zeros_like(real_bgr)
    diff_vis[:, :, 1] = full_real_grad  # Real edges in Green
    diff_vis[:, :, 2] = full_cad_grad   # Warped CAD edges in Red (yellow = aligned)

    metrics = RegistrationMetrics(
        success=success,
        method_used=method_name,
        transform_type=tf_type,
        working_size_wh=(rw_w, rw_h),
        orb_good_matches=good_matches,
        orb_inliers=inliers,
        inlier_ratio=round(inliers / good_matches, 4) if good_matches > 0 else 0.0,
        ecc_correlation=round(ecc_cc, 4),
        gradient_ncc=round(grad_ncc, 4),
        edge_overlap_score=round(edge_ov, 4),
        failure_reason=failure_reason,
    )
    return RegistrationResult(mat_full, metrics, overlay, diff_vis, match_vis)


def save_registration_outputs(result: RegistrationResult, output_dir: Path) -> None:
    """Save registration overlay, difference visualization, feature matches, and metrics JSON."""
    import json

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "registration_overlay.png"), result.overlay_image)
    cv2.imwrite(str(output_dir / "registration_diff.png"), result.difference_image)
    cv2.imwrite(str(output_dir / "feature_matches.png"), result.feature_match_image)
    with (output_dir / "registration_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result.metrics.to_dict(), handle, indent=2)
