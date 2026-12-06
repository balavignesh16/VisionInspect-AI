"""Component ROI extraction and projection for VisionInspect AI Phase 1."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.dataset_loader import ComponentSpec


@dataclass(frozen=True)
class ComponentROI:
    """CAD and projected real-image ROI metadata for a single component."""

    stencil_value: int
    name: str
    node_id: int
    pixel_area: int
    visibility_status: str  # "INSPECTABLE", "OCCLUDED_IN_CAD_VIEW", or "LOW_VISIBILITY"
    cad_bbox_xywh: tuple[int, int, int, int] | None
    cad_centroid_xy: tuple[float, float] | None
    projected_bbox_xywh: tuple[int, int, int, int] | None
    expanded_bbox_xywh: tuple[int, int, int, int] | None
    projected_centroid_xy: tuple[float, float] | None
    cad_binary_mask: np.ndarray | None
    projected_binary_mask: np.ndarray | None


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Compute tight (x, y, w, h) bounding box for a non-empty binary mask."""
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def _expand_bbox(
    bbox_xywh: tuple[int, int, int, int],
    img_wh: tuple[int, int],
    padding_px: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    """Expand a bounding box by max(padding_px, padding_ratio * size) clamped to image bounds."""
    x, y, w, h = bbox_xywh
    img_w, img_h = img_wh
    pad_x = max(padding_px, int(round(w * padding_ratio)))
    pad_y = max(padding_px, int(round(h * padding_ratio)))

    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(img_w, x + w + pad_x)
    y1 = min(img_h, y + h + pad_y)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def extract_component_rois(
    stencil_map: np.ndarray,
    components: tuple[ComponentSpec, ...],
    transform_3x3: np.ndarray,
    real_wh: tuple[int, int],
    registration_success: bool,
    min_visible_area_px: int = 150,
    roi_padding_px: int = 40,
    roi_padding_ratio: float = 0.25,
) -> list[ComponentROI]:
    """Extract CAD binary masks, visibility triage, and projected real-image ROIs."""
    real_w, real_h = real_wh
    rois: list[ComponentROI] = []

    for comp in components:
        cad_mask = np.where(stencil_map == comp.stencil_value, 255, 0).astype(np.uint8)
        pixel_area = int(np.count_nonzero(cad_mask))

        if pixel_area == 0:
            rois.append(
                ComponentROI(
                    stencil_value=comp.stencil_value,
                    name=comp.name,
                    node_id=comp.node_id,
                    pixel_area=0,
                    visibility_status="OCCLUDED_IN_CAD_VIEW",
                    cad_bbox_xywh=None,
                    cad_centroid_xy=None,
                    projected_bbox_xywh=None,
                    expanded_bbox_xywh=None,
                    projected_centroid_xy=None,
                    cad_binary_mask=None,
                    projected_binary_mask=None,
                )
            )
            continue

        cad_bbox = _bbox_from_mask(cad_mask)
        ys, xs = np.where(cad_mask > 0)
        cad_centroid = (float(xs.mean()), float(ys.mean()))

        if pixel_area < min_visible_area_px:
            vis_status = "LOW_VISIBILITY"
        else:
            vis_status = "INSPECTABLE"

        if registration_success:
            warped_mask = cv2.warpPerspective(
                cad_mask,
                transform_3x3,
                (real_w, real_h),
                flags=cv2.INTER_NEAREST,
            )
            proj_bbox = _bbox_from_mask(warped_mask)
            if proj_bbox is not None:
                pys, pxs = np.where(warped_mask > 0)
                proj_centroid = (float(pxs.mean()), float(pys.mean()))
                expanded_bbox = _expand_bbox(
                    proj_bbox, (real_w, real_h), roi_padding_px, roi_padding_ratio
                )
            else:
                proj_centroid = None
                expanded_bbox = None
        else:
            warped_mask = None
            proj_bbox = None
            proj_centroid = None
            expanded_bbox = None

        rois.append(
            ComponentROI(
                stencil_value=comp.stencil_value,
                name=comp.name,
                node_id=comp.node_id,
                pixel_area=pixel_area,
                visibility_status=vis_status,
                cad_bbox_xywh=cad_bbox,
                cad_centroid_xy=cad_centroid,
                projected_bbox_xywh=proj_bbox,
                expanded_bbox_xywh=expanded_bbox,
                projected_centroid_xy=proj_centroid,
                cad_binary_mask=cad_mask,
                projected_binary_mask=warped_mask,
            )
        )

    return rois
