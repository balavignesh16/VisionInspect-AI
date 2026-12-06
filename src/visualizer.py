"""Phase 1 inspection result visualization with consistent status colors."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.component_verifier import ComponentVerificationResult
from src.roi_extractor import ComponentROI

# Consistent BGR colors across all datasets
STATUS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "PRESENT": (40, 190, 60),               # Green
    "ABSENT": (40, 40, 230),                # Red
    "UNCERTAIN": (0, 210, 240),             # Yellow
    "LOW_VISIBILITY": (150, 150, 150),      # Gray
    "OCCLUDED_IN_CAD_VIEW": (90, 90, 90),   # Dark Gray (legend only)
}


def _draw_legend(canvas: np.ndarray, results: list[ComponentVerificationResult]) -> np.ndarray:
    """Append a component-level result legend bar at the bottom of the image."""
    h, w = canvas.shape[:2]
    counts: dict[str, int] = {k: 0 for k in STATUS_COLORS_BGR}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1

    legend_h = max(90, h // 22)
    panel = np.full((legend_h, w, 3), 30, dtype=np.uint8)

    items = [
        ("PRESENT", STATUS_COLORS_BGR["PRESENT"]),
        ("ABSENT", STATUS_COLORS_BGR["ABSENT"]),
        ("UNCERTAIN", STATUS_COLORS_BGR["UNCERTAIN"]),
        ("LOW_VISIBILITY", STATUS_COLORS_BGR["LOW_VISIBILITY"]),
        ("OCCLUDED_IN_CAD_VIEW", STATUS_COLORS_BGR["OCCLUDED_IN_CAD_VIEW"]),
    ]
    font_scale = max(0.55, w / 4200.0)
    thickness = max(1, w // 2000)
    x_cursor = 30
    y_center = legend_h // 2 + 8

    for label, color in items:
        box_sz = max(20, legend_h // 3)
        y_box = (legend_h - box_sz) // 2
        cv2.rectangle(panel, (x_cursor, y_box), (x_cursor + box_sz, y_box + box_sz), color, -1)
        cv2.rectangle(panel, (x_cursor, y_box), (x_cursor + box_sz, y_box + box_sz), (255, 255, 255), 1)
        text = f"{label}: {counts.get(label, 0)}"
        cv2.putText(
            panel,
            text,
            (x_cursor + box_sz + 12, y_center),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (245, 245, 245),
            thickness,
            cv2.LINE_AA,
        )
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        x_cursor += box_sz + tw + 48

    return np.vstack([canvas, panel])


def render_annotated_cad(
    cad_bgr: np.ndarray,
    results: list[ComponentVerificationResult],
) -> np.ndarray:
    """Render CAD image with component bounding boxes and stencil labels."""
    canvas = cad_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(h, w) // 900)
    font_scale = max(0.48, min(h, w) / 2400.0)

    # Draw largest components first so smaller fasteners remain visible on top
    ordered = sorted(results, key=lambda r: r.pixel_area, reverse=True)
    for r in ordered:
        if r.cad_bbox_xywh is None or r.status == "OCCLUDED_IN_CAD_VIEW":
            continue
        x, y, bw, bh = r.cad_bbox_xywh
        color = STATUS_COLORS_BGR[r.status]
        cv2.rectangle(canvas, (x, y), (x + bw - 1, y + bh - 1), color, thickness)
        label = f"{r.stencil_value}:{r.name}"
        cv2.putText(
            canvas,
            label,
            (x + 4, max(24, y + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return _draw_legend(canvas, results)


def render_annotated_real(
    real_bgr: np.ndarray,
    rois: list[ComponentROI],
    results: list[ComponentVerificationResult],
) -> np.ndarray:
    """Render real assembly image with status-colored mask highlights, boxes, and legend."""
    canvas = real_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(h, w) // 800)
    font_scale = max(0.50, min(h, w) / 2300.0)

    roi_by_id = {r.stencil_value: r for r in rois}
    # Highlight smaller/fastener components after large structural parts
    ordered = sorted(results, key=lambda r: r.pixel_area, reverse=True)

    overlay = canvas.copy()
    for r in ordered:
        if r.status == "OCCLUDED_IN_CAD_VIEW":
            continue
        roi = roi_by_id.get(r.stencil_value)
        if roi is None or roi.projected_binary_mask is None:
            continue
        color = STATUS_COLORS_BGR[r.status]
        # Only tint non-huge components so the main box doesn't wash out the whole photo
        if r.pixel_area < 200_000:
            fg = roi.projected_binary_mask > 0
            overlay[fg] = color

    canvas = cv2.addWeighted(canvas, 0.72, overlay, 0.28, 0.0)

    for r in ordered:
        if r.status == "OCCLUDED_IN_CAD_VIEW" or r.projected_bbox_xywh is None:
            continue
        x, y, bw, bh = r.projected_bbox_xywh
        color = STATUS_COLORS_BGR[r.status]
        cv2.rectangle(canvas, (x, y), (x + bw - 1, y + bh - 1), color, thickness)
        score_str = f" ({r.presence_score:.2f})" if r.presence_score is not None else ""
        label = f"{r.stencil_value}:{r.status}{score_str}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        ly = max(th + 8, y - 4)
        lx = min(x, max(0, w - tw - 10))
        cv2.rectangle(canvas, (lx, ly - th - 6), (lx + tw + 8, ly + baseline), color, -1)
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        txt_col = (0, 0, 0) if lum > 140 else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (lx + 4, ly - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            txt_col,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return _draw_legend(canvas, results)


def save_inspection_visuals(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    rois: list[ComponentROI],
    results: list[ComponentVerificationResult],
    output_dir: Path,
) -> dict[str, Path]:
    """Save annotated CAD and real inspection images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cad_out = output_dir / "annotated_cad.png"
    real_out = output_dir / "annotated_real.png"
    cv2.imwrite(str(cad_out), render_annotated_cad(cad_bgr, results))
    cv2.imwrite(str(real_out), render_annotated_real(real_bgr, rois, results))
    return {"annotated_cad": cad_out, "annotated_real": real_out}
