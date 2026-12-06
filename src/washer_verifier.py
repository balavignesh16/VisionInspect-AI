"""Dedicated annular washer verification for VisionInspect AI Phase 2.1.

Evaluates washer presence using multiple independent cues:
1. Outer contour edge continuity around the expected washer boundary.
2. Radial gradient profile (boundary peak vs. surrounding plate).
3. Annular region edge density.
4. Local intensity/gradient contrast against the surrounding plate.
5. Structural gradient NCC with bounded local alignment.

Note: Heuristic scores produced here are normalized multi-cue evidence scores
in [0.0, 1.0], NOT calibrated statistical probabilities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class WasherConfig:
    """Configurable thresholds for dedicated washer verification."""

    present_threshold: float = 0.50
    absent_threshold: float = 0.32
    max_local_shift_px: int = 8
    min_cluster_area_px: int = 80
    cluster_radius_px: int = 260


@dataclass(frozen=True)
class WasherEvidence:
    """Multi-cue annular measurements for a washer component."""

    cluster_area_px: int
    cluster_bbox_xywh: tuple[int, int, int, int]
    outer_edge_continuity: float
    radial_gradient_ratio: float
    annular_edge_density: float
    plate_contrast_ratio: float
    gradient_ncc: float
    best_shift_xy: tuple[int, int]
    alpha_non_opaque_fraction: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize washer evidence to a JSON-compatible dictionary."""
        return asdict(self)


def extract_washer_cluster(
    binary_mask: np.ndarray,
    cluster_radius_px: int = 260,
) -> tuple[np.ndarray, tuple[int, int, int, int], int]:
    """Group nearby washer fragments around the largest fragment, filtering stray specks."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if num_labels <= 1:
        ys, xs = np.where(binary_mask > 0)
        if ys.size == 0:
            return binary_mask, (0, 0, 1, 1), 0
        x0, y0 = int(xs.min()), int(ys.min())
        x1, y1 = int(xs.max()), int(ys.max())
        return binary_mask, (x0, y0, x1 - x0 + 1, y1 - y0 + 1), int(ys.size)

    fg_areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(fg_areas)) + 1
    cx0, cy0 = float(centroids[best_idx][0]), float(centroids[best_idx][1])

    cluster_mask = np.zeros_like(binary_mask, dtype=np.uint8)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 30 and idx != best_idx:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        if np.hypot(cx - cx0, cy - cy0) <= cluster_radius_px:
            cluster_mask[labels == idx] = 255

    ys, xs = np.where(cluster_mask > 0)
    if ys.size == 0:
        return binary_mask, (0, 0, 1, 1), 0
    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()), int(ys.max())
    return cluster_mask, (x0, y0, x1 - x0 + 1, y1 - y0 + 1), int(ys.size)


def _extract_outer_boundary_band(washer_patch: np.ndarray) -> np.ndarray:
    """Extract the outer rim of the washer using its filled convex hull perimeter."""
    ys, xs = np.where(washer_patch > 0)
    if ys.size < 20:
        return washer_patch > 0

    pts = np.column_stack([xs, ys]).astype(np.int32)
    hull = cv2.convexHull(pts)
    hull_mask = np.zeros_like(washer_patch, dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=5)
    # Keep outer boundary pixels that are adjacent to actual washer pixels
    near_washer = cv2.dilate(washer_patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    outer_band = (hull_mask > 0) & near_washer
    if int(np.sum(outer_band)) < 15:
        morph_grad = cv2.morphologyEx(
            washer_patch, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        return morph_grad > 0
    return outer_band


def verify_washer_component(
    cad_grad: np.ndarray,
    real_grad: np.ndarray,
    real_gray: np.ndarray,
    real_edges: np.ndarray,
    real_edges_dil: np.ndarray,
    projected_binary_mask: np.ndarray,
    registration_grad_ncc: float,
    non_opaque_alpha_mask: np.ndarray | None = None,
    config: WasherConfig | None = None,
) -> tuple[str, float | None, float, tuple[int, int, int, int], WasherEvidence | None, str]:
    """Verify a washer component using annular geometry and multi-cue alignment.

    Returns:
        (status, heuristic_score, evidence_quality, bbox_xywh, evidence, reason)
    """
    cfg = config or WasherConfig()
    cluster_mask, (px, py, pw, ph), cluster_area = extract_washer_cluster(
        projected_binary_mask, cluster_radius_px=cfg.cluster_radius_px
    )
    if cluster_area < cfg.min_cluster_area_px or pw < 8 or ph < 8:
        return (
            "LOW_VISIBILITY",
            None,
            0.15,
            (px, py, pw, ph),
            None,
            f"Washer cluster area ({cluster_area} px) below minimum inspectable threshold.",
        )

    h_img, w_img = real_gray.shape[:2]
    washer_patch = cluster_mask[py : py + ph, px : px + pw]
    outer_band = _extract_outer_boundary_band(washer_patch)

    # Bounded local alignment maximizing real gradient energy along outer washer boundary
    best_dx, best_dy = 0, 0
    best_band_grad = -1.0
    step = 2
    for dy in range(-cfg.max_local_shift_px, cfg.max_local_shift_px + 1, step):
        for dx in range(-cfg.max_local_shift_px, cfg.max_local_shift_px + 1, step):
            sx_try = px + dx
            sy_try = py + dy
            if sx_try < 0 or sy_try < 0 or sx_try + pw > w_img or sy_try + ph > h_img:
                continue
            cand_grad = real_grad[sy_try : sy_try + ph, sx_try : sx_try + pw]
            score_try = float(np.mean(cand_grad[outer_band]))
            if score_try > best_band_grad:
                best_band_grad = score_try
                best_dx, best_dy = dx, dy

    sx = int(np.clip(px + best_dx, 0, max(0, w_img - pw)))
    sy = int(np.clip(py + best_dy, 0, max(0, h_img - ph)))

    real_grad_p = real_grad[sy : sy + ph, sx : sx + pw]
    real_gray_p = real_gray[sy : sy + ph, sx : sx + pw]
    real_edges_p = real_edges[sy : sy + ph, sx : sx + pw]
    real_edges_dil_p = real_edges_dil[sy : sy + ph, sx : sx + pw]
    cad_grad_p = cad_grad[py : py + ph, px : px + pw]

    # 1. Outer contour edge continuity
    outer_cnt = int(np.sum(outer_band))
    outer_edge_continuity = (
        float(np.sum((real_edges_dil_p > 0) & outer_band) / outer_cnt)
        if outer_cnt > 0
        else 0.0
    )

    # 2. Radial gradient profile: outer washer boundary vs surrounding plate
    pad = 24
    rx0, ry0 = max(0, sx - pad), max(0, sy - pad)
    rx1, ry1 = min(w_img, sx + pw + pad), min(h_img, sy + ph + pad)
    padded_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    padded_mask[sy - ry0 : sy - ry0 + ph, sx - rx0 : sx - rx0 + pw] = washer_patch
    surr_outer = cv2.dilate(padded_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    surr_inner = cv2.dilate(padded_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    plate_annulus = surr_outer & (~surr_inner)

    real_grad_win = real_grad[ry0:ry1, rx0:rx1]
    real_gray_win = real_gray[ry0:ry1, rx0:rx1]
    boundary_grad_mean = float(np.mean(real_grad_p[outer_band])) if outer_cnt > 0 else 0.0
    plate_grad_mean = (
        float(np.mean(real_grad_win[plate_annulus]))
        if int(np.sum(plate_annulus)) >= 30
        else 5.0
    )
    radial_gradient_ratio = float(boundary_grad_mean / max(4.0, plate_grad_mean))

    # 3. Annular region edge density
    ring_band = (
        cv2.dilate(washer_patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    )
    ring_cnt = max(1, int(np.sum(ring_band)))
    annular_edge_density = float(np.sum((real_edges_p > 0) & ring_band) / ring_cnt)

    # 4. Local intensity contrast against surrounding plate
    fg = washer_patch > 0
    fg_std = float(np.std(real_gray_p[fg].astype(np.float32)))
    plate_std = (
        float(np.std(real_gray_win[plate_annulus].astype(np.float32)))
        if int(np.sum(plate_annulus)) >= 30
        else fg_std
    )
    plate_contrast_ratio = float(fg_std / max(2.5, plate_std))

    # 5. Structural gradient NCC
    a = cad_grad_p[fg].astype(np.float32)
    b = real_grad_p[fg].astype(np.float32)
    sa, sb = float(np.std(a)), float(np.std(b))
    grad_ncc = (
        float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))
        if (sa > 1e-6 and sb > 1e-6)
        else 0.0
    )

    alpha_frac = 0.0
    if non_opaque_alpha_mask is not None:
        alpha_p = non_opaque_alpha_mask[sy : sy + ph, sx : sx + pw]
        alpha_frac = float(np.sum(alpha_p & fg) / max(1, int(np.sum(fg))))

    # Normalized cues in [0, 1]
    s_cont = float(np.clip(outer_edge_continuity / 0.65, 0.0, 1.0))
    s_radial = float(np.clip((radial_gradient_ratio - 1.0) / 3.0, 0.0, 1.0))
    s_den = float(np.clip(annular_edge_density / 0.12, 0.0, 1.0))
    s_ctr = float(np.clip(plate_contrast_ratio / 2.0, 0.0, 1.0))
    s_ncc = float(np.clip((grad_ncc + 0.10) / 0.70, 0.0, 1.0))

    heuristic_score = float(
        0.35 * s_cont
        + 0.25 * s_radial
        + 0.15 * s_den
        + 0.15 * s_ctr
        + 0.10 * s_ncc
    )

    area_factor = float(np.clip(cluster_area / 2000.0, 0.25, 1.0))
    reg_factor = float(np.clip(registration_grad_ncc / 0.50, 0.30, 1.0))
    evidence_quality = round(0.5 * area_factor + 0.5 * reg_factor, 4)

    if heuristic_score >= cfg.present_threshold:
        status = "PRESENT"
        reason = (
            f"Washer annular score {heuristic_score:.3f} >= {cfg.present_threshold:.2f} "
            f"(outer_cont={outer_edge_continuity:.2f}, radial_ratio={radial_gradient_ratio:.2f})."
        )
    elif heuristic_score <= cfg.absent_threshold:
        status = "ABSENT"
        reason = (
            f"Washer annular score {heuristic_score:.3f} <= {cfg.absent_threshold:.2f} "
            f"(outer_cont={outer_edge_continuity:.2f}, radial_ratio={radial_gradient_ratio:.2f})."
        )
    else:
        status = "UNCERTAIN"
        reason = (
            f"Washer annular score {heuristic_score:.3f} in uncertain band "
            f"({cfg.absent_threshold:.2f}, {cfg.present_threshold:.2f})."
        )

    evidence = WasherEvidence(
        cluster_area_px=cluster_area,
        cluster_bbox_xywh=(sx, sy, pw, ph),
        outer_edge_continuity=round(outer_edge_continuity, 4),
        radial_gradient_ratio=round(radial_gradient_ratio, 4),
        annular_edge_density=round(annular_edge_density, 4),
        plate_contrast_ratio=round(plate_contrast_ratio, 4),
        gradient_ncc=round(grad_ncc, 4),
        best_shift_xy=(best_dx, best_dy),
        alpha_non_opaque_fraction=round(alpha_frac, 4),
    )
    return status, round(heuristic_score, 4), evidence_quality, (sx, sy, pw, ph), evidence, reason
