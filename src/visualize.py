"""Visualization generators for VisionInspect AI Phase 0."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import cv2
import numpy as np

from src.audit import ComponentAreaStats, extract_primary_stencil_map
from src.dataset_loader import TestCasePaths, load_image_cv2

logger = logging.getLogger(__name__)


def deterministic_bgr_color(stencil_value: int) -> tuple[int, int, int]:
    """Generate a deterministic, visually distinct BGR color for a stencil value."""
    if stencil_value <= 0:
        return (0, 0, 0)
    # Golden-ratio hue stepping in HSV space for high perceptual separation
    hue = int(((stencil_value * 0.618033988749895) % 1.0) * 180)
    sat = 215 if (stencil_value % 2 == 1) else 255
    val = 245 if (stencil_value % 3 != 0) else 200
    hsv = np.uint8([[[hue, sat, val]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def _sanitize_filename(name: str) -> str:
    """Convert a component name into a safe cross-platform filename stem."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return cleaned or "component"


def _to_bgr(image: np.ndarray, bg_color: tuple[int, int, int] = (240, 240, 240)) -> np.ndarray:
    """Convert grayscale or BGRA image to 3-channel BGR, compositing alpha if present."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 3:
        return image.copy()
    if image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bg = np.full_like(bgr, bg_color, dtype=np.float32)
        composited = bgr * alpha + bg * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported channel count: {image.shape}")


def colorize_stencil_map(
    stencil_map: np.ndarray, components: list[ComponentAreaStats]
) -> np.ndarray:
    """Create a deterministic BGR colorized visualization of the stencil mask."""
    h, w = stencil_map.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for comp in components:
        if comp.stencil_value <= 0 or not comp.present_in_mask:
            continue
        color_mask[stencil_map == comp.stencil_value] = deterministic_bgr_color(
            comp.stencil_value
        )
    return color_mask


def save_per_component_masks(
    stencil_map: np.ndarray,
    components: list[ComponentAreaStats],
    output_dir: Path,
) -> int:
    """Write individual binary (0/255) PNG masks for every component."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for comp in components:
        binary = np.where(stencil_map == comp.stencil_value, 255, 0).astype(np.uint8)
        filename = f"{comp.stencil_value:02d}_{_sanitize_filename(comp.name)}.png"
        out_path = output_dir / filename
        if not cv2.imwrite(str(out_path), binary):
            raise IOError(f"Failed to write binary mask: {out_path}")
        written += 1
    return written


def create_cad_overlay(
    cad_bgr: np.ndarray,
    stencil_map: np.ndarray,
    color_mask: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Overlay deterministic colored segmentation mask onto the CAD image."""
    if cad_bgr.shape[:2] != stencil_map.shape[:2]:
        raise ValueError(
            f"CAD shape {cad_bgr.shape[:2]} does not match mask shape {stencil_map.shape[:2]}"
        )
    overlay = cad_bgr.copy()
    fg_mask = stencil_map > 0
    blended = cv2.addWeighted(cad_bgr, 1.0 - alpha, color_mask, alpha, 0.0)
    overlay[fg_mask] = blended[fg_mask]
    return overlay


def create_cad_bboxes(
    cad_bgr: np.ndarray,
    components: list[ComponentAreaStats],
) -> np.ndarray:
    """Draw deterministic colored bounding boxes and stencil labels on the CAD image."""
    canvas = cad_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(h, w) // 900)
    font_scale = max(0.45, min(h, w) / 2400.0)
    font_thickness = max(1, thickness - 1)

    for comp in components:
        if not comp.present_in_mask or comp.bbox_xywh is None:
            continue
        x, y, bw, bh = comp.bbox_xywh
        color = deterministic_bgr_color(comp.stencil_value)
        cv2.rectangle(canvas, (x, y), (x + bw - 1, y + bh - 1), color, thickness)

        label = f"{comp.stencil_value}:{comp.name}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        label_y = max(th + 6, y - 4)
        label_x = min(x, max(0, w - tw - 8))
        cv2.rectangle(
            canvas,
            (label_x, label_y - th - 4),
            (label_x + tw + 6, label_y + baseline),
            color,
            -1,
        )
        # Choose dark or light text based on color luminance
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        text_color = (0, 0, 0) if lum > 140 else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (label_x + 3, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )
    return canvas


def create_area_stats_chart(
    case_name: str,
    components: list[ComponentAreaStats],
) -> np.ndarray:
    """Render a horizontal bar chart of component pixel areas using OpenCV."""
    sorted_comps = sorted(components, key=lambda c: c.pixel_count, reverse=True)
    row_h = 34
    top_margin = 70
    bottom_margin = 30
    left_margin = 430
    right_margin = 220
    bar_max_w = 700
    width = left_margin + bar_max_w + right_margin
    height = top_margin + len(sorted_comps) * row_h + bottom_margin

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(
        canvas,
        f"{case_name} - Component Pixel-Area Statistics ({len(sorted_comps)} components)",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )

    max_pixels = max((c.pixel_count for c in sorted_comps), default=1)
    max_pixels = max(max_pixels, 1)

    for idx, comp in enumerate(sorted_comps):
        y0 = top_margin + idx * row_h
        y_center = y0 + row_h // 2 + 5
        color = deterministic_bgr_color(comp.stencil_value)

        label = f"[{comp.stencil_value:02d}] {comp.name}"
        if len(label) > 38:
            label = label[:35] + "..."
        cv2.putText(
            canvas,
            label,
            (20, y_center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (40, 40, 40),
            1,
            cv2.LINE_AA,
        )

        bar_w = max(2, int((comp.pixel_count / max_pixels) * bar_max_w))
        cv2.rectangle(
            canvas,
            (left_margin, y0 + 6),
            (left_margin + bar_w, y0 + row_h - 6),
            color,
            -1,
        )
        cv2.rectangle(
            canvas,
            (left_margin, y0 + 6),
            (left_margin + bar_w, y0 + row_h - 6),
            (80, 80, 80),
            1,
        )

        stat_text = f"{comp.pixel_count:,} px ({comp.area_percent:.2f}%)"
        cv2.putText(
            canvas,
            stat_text,
            (left_margin + bar_w + 12, y_center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    return canvas


def _fit_tile(image: np.ndarray, tile_w: int, tile_h: int) -> np.ndarray:
    """Resize image preserving aspect ratio and pad into a fixed tile."""
    h, w = image.shape[:2]
    scale = min(tile_w / w, tile_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    tile = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
    x_off = (tile_w - new_w) // 2
    y_off = (tile_h - new_h) // 2
    tile[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return tile


def create_contact_sheet(
    case: TestCasePaths,
    cad_bgr: np.ndarray,
    color_mask: np.ndarray,
) -> np.ndarray:
    """Create a labeled contact sheet with CAD, mask, and all real-image samples."""
    tiles_spec: list[tuple[str, np.ndarray]] = [
        (f"CAD: {case.cad_path.name} ({cad_bgr.shape[1]}x{cad_bgr.shape[0]})", cad_bgr),
        (
            f"Mask: {case.mask_path.name} ({color_mask.shape[1]}x{color_mask.shape[0]})",
            color_mask,
        ),
    ]
    for real_path in case.real_image_paths:
        real_bgr = _to_bgr(load_image_cv2(real_path))
        tiles_spec.append(
            (f"Real: {real_path.name} ({real_bgr.shape[1]}x{real_bgr.shape[0]})", real_bgr)
        )

    cols = 3 if len(tiles_spec) > 3 else len(tiles_spec)
    rows = int(np.ceil(len(tiles_spec) / cols))
    tile_w = 720
    tile_h = 480
    header_h = 44
    pad = 24
    title_h = 56

    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = title_h + pad + rows * (tile_h + header_h + pad)
    sheet = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)

    cv2.putText(
        sheet,
        f"{case.case_name} Contact Sheet (CAD, Segmentation Mask, Real Samples)",
        (pad, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    for idx, (label, img) in enumerate(tiles_spec):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (tile_w + pad)
        y0 = title_h + pad + row * (tile_h + header_h + pad)

        cv2.rectangle(
            sheet, (x0, y0), (x0 + tile_w, y0 + header_h), (45, 52, 64), -1
        )
        cv2.putText(
            sheet,
            label,
            (x0 + 12, y0 + 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        tile = _fit_tile(img, tile_w, tile_h)
        sheet[y0 + header_h : y0 + header_h + tile_h, x0 : x0 + tile_w] = tile
        cv2.rectangle(
            sheet,
            (x0, y0),
            (x0 + tile_w, y0 + header_h + tile_h),
            (180, 180, 180),
            1,
        )

    return sheet


def generate_case_visualizations(
    case: TestCasePaths,
    components: list[ComponentAreaStats],
    output_root: Path,
) -> dict[str, Path]:
    """Generate and save all Phase 0 visualizations for a test case."""
    case_out = output_root / case.case_name
    case_out.mkdir(parents=True, exist_ok=True)

    cad_raw = load_image_cv2(case.cad_path)
    cad_bgr = _to_bgr(cad_raw)
    mask_raw = load_image_cv2(case.mask_path)
    stencil_map, _, _ = extract_primary_stencil_map(mask_raw)

    color_mask = colorize_stencil_map(stencil_map, components)
    mask_vis_path = case_out / "mask_colorized.png"
    cv2.imwrite(str(mask_vis_path), color_mask)

    overlay = create_cad_overlay(cad_bgr, stencil_map, color_mask)
    overlay_path = case_out / "cad_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    bboxes = create_cad_bboxes(cad_bgr, components)
    bboxes_path = case_out / "cad_bboxes.png"
    cv2.imwrite(str(bboxes_path), bboxes)

    comp_dir = case_out / "component_masks"
    save_per_component_masks(stencil_map, components, comp_dir)

    area_chart = create_area_stats_chart(case.case_name, components)
    area_chart_path = case_out / "component_area_stats.png"
    cv2.imwrite(str(area_chart_path), area_chart)

    contact_sheet = create_contact_sheet(case, cad_bgr, color_mask)
    contact_sheet_path = case_out / "contact_sheet.png"
    cv2.imwrite(str(contact_sheet_path), contact_sheet)

    logger.info("Generated all Phase 0 visualizations for %s in %s", case.case_name, case_out)
    return {
        "mask_colorized": mask_vis_path,
        "cad_overlay": overlay_path,
        "cad_bboxes": bboxes_path,
        "component_masks_dir": comp_dir,
        "component_area_stats": area_chart_path,
        "contact_sheet": contact_sheet_path,
    }
