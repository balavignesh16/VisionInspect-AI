"""Dataset inspection and statistical audit for VisionInspect AI Phase 0."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.dataset_loader import (
    ComponentSpec,
    ParsedMapping,
    TestCasePaths,
    load_image_cv2,
    load_image_pil,
    parse_component_mapping,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageAuditInfo:
    """Technical metadata for a single image file."""

    filename: str
    relative_path: str
    file_size_bytes: int
    width: int
    height: int
    channels: int
    pil_mode: str
    cv2_shape: tuple[int, ...]
    dtype: str
    has_alpha_channel: bool
    alpha_min_max: tuple[int, int] | None


@dataclass(frozen=True)
class MaskChannelAudit:
    """Channel-level unique-value analysis for a segmentation mask."""

    channel_index: int
    channel_label_bgr: str
    unique_values: list[int]
    unique_count: int
    min_value: int
    max_value: int


@dataclass(frozen=True)
class ComponentAreaStats:
    """Pixel area and bounding box statistics for one component in the mask."""

    stencil_value: int
    name: str
    node_id: int
    present_in_mask: bool
    pixel_count: int
    area_percent: float
    bbox_xywh: tuple[int, int, int, int] | None


@dataclass(frozen=True)
class CaseAuditReport:
    """Complete Phase 0 audit report for one test case."""

    case_name: str
    json_mask_key: str
    resolved_mask_filename: str
    mask_key_matches_filename: bool
    mapped_component_count: int
    cad_and_mask_dimensions_match: bool
    mask_channels_identical: bool
    stencil_channel_index: int
    stencil_channel_label: str
    all_json_stencils_present_in_mask: bool
    missing_json_stencils: list[int]
    unmapped_nonzero_mask_stencils: list[int]
    images: list[ImageAuditInfo]
    mask_channels: list[MaskChannelAudit]
    components: list[ComponentAreaStats]


def inspect_image(image_path: Path, dataset_root: Path) -> ImageAuditInfo:
    """Inspect a single image using both Pillow and OpenCV."""
    pil_img = load_image_pil(image_path)
    cv_img = load_image_cv2(image_path)

    height, width = cv_img.shape[:2]
    channels = 1 if cv_img.ndim == 2 else int(cv_img.shape[2])
    has_alpha = channels == 4 or ("A" in pil_img.mode)

    alpha_min_max: tuple[int, int] | None = None
    if channels == 4:
        alpha = cv_img[:, :, 3]
        alpha_min_max = (int(alpha.min()), int(alpha.max()))
    elif "A" in pil_img.mode:
        alpha_band = np.asarray(pil_img.getchannel("A"))
        alpha_min_max = (int(alpha_band.min()), int(alpha_band.max()))

    return ImageAuditInfo(
        filename=image_path.name,
        relative_path=str(image_path.relative_to(dataset_root)).replace("\\", "/"),
        file_size_bytes=image_path.stat().st_size,
        width=int(width),
        height=int(height),
        channels=channels,
        pil_mode=pil_img.mode,
        cv2_shape=tuple(int(dim) for dim in cv_img.shape),
        dtype=str(cv_img.dtype),
        has_alpha_channel=has_alpha,
        alpha_min_max=alpha_min_max,
    )


def analyze_mask_channels(mask_cv: np.ndarray) -> tuple[list[MaskChannelAudit], bool]:
    """Inspect unique pixel values in every channel of the mask."""
    if mask_cv.ndim == 2:
        unique_vals = [int(v) for v in np.unique(mask_cv)]
        return (
            [
                MaskChannelAudit(
                    channel_index=0,
                    channel_label_bgr="Gray",
                    unique_values=unique_vals,
                    unique_count=len(unique_vals),
                    min_value=min(unique_vals),
                    max_value=max(unique_vals),
                )
            ],
            True,
        )

    channel_labels = ["B", "G", "R", "A"]
    audits: list[MaskChannelAudit] = []
    channels = mask_cv.shape[2]
    for ch in range(channels):
        plane = mask_cv[:, :, ch]
        unique_vals = [int(v) for v in np.unique(plane)]
        label = channel_labels[ch] if ch < len(channel_labels) else f"Ch{ch}"
        audits.append(
            MaskChannelAudit(
                channel_index=ch,
                channel_label_bgr=label,
                unique_values=unique_vals,
                unique_count=len(unique_vals),
                min_value=min(unique_vals),
                max_value=max(unique_vals),
            )
        )

    rgb_equal = True
    if channels >= 3:
        rgb_equal = bool(
            np.array_equal(mask_cv[:, :, 0], mask_cv[:, :, 1])
            and np.array_equal(mask_cv[:, :, 0], mask_cv[:, :, 2])
        )
    elif channels == 2:
        rgb_equal = bool(np.array_equal(mask_cv[:, :, 0], mask_cv[:, :, 1]))

    return audits, rgb_equal


def extract_primary_stencil_map(mask_cv: np.ndarray) -> tuple[np.ndarray, int, str]:
    """Return the 2D stencil map and the channel index/label that encodes it."""
    if mask_cv.ndim == 2:
        return mask_cv, 0, "Gray"

    channel_labels = ["B", "G", "R", "A"]
    channels = mask_cv.shape[2]

    # Check if all RGB(A) channels are identical
    if channels >= 3 and np.array_equal(mask_cv[:, :, 0], mask_cv[:, :, 1]) and np.array_equal(mask_cv[:, :, 0], mask_cv[:, :, 2]):
        return mask_cv[:, :, 0], 0, "B=G=R"

    # Otherwise, find the channel(s) containing non-zero stencil values
    active_channels = [ch for ch in range(channels) if np.any(mask_cv[:, :, ch] != 0)]
    if len(active_channels) == 1:
        ch = active_channels[0]
        label = channel_labels[ch] if ch < len(channel_labels) else f"Ch{ch}"
        logger.info("Stencil values encoded solely in channel %d (%s)", ch, label)
        return mask_cv[:, :, ch], ch, label

    if len(active_channels) == 0:
        return mask_cv[:, :, 0], 0, channel_labels[0]

    raise ValueError(
        f"Multiple non-identical mask channels contain non-zero values: {active_channels}"
    )


def compute_component_stats(
    stencil_map: np.ndarray, components: tuple[ComponentSpec, ...]
) -> list[ComponentAreaStats]:
    """Compute pixel count, area percentage, and bounding box for each mapped component."""
    total_pixels = int(stencil_map.shape[0] * stencil_map.shape[1])
    stats: list[ComponentAreaStats] = []

    for comp in components:
        ys, xs = np.where(stencil_map == comp.stencil_value)
        pixel_count = int(ys.size)
        if pixel_count > 0:
            x_min = int(xs.min())
            y_min = int(ys.min())
            x_max = int(xs.max())
            y_max = int(ys.max())
            bbox = (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)
            present = True
        else:
            bbox = None
            present = False

        stats.append(
            ComponentAreaStats(
                stencil_value=comp.stencil_value,
                name=comp.name,
                node_id=comp.node_id,
                present_in_mask=present,
                pixel_count=pixel_count,
                area_percent=round((pixel_count / total_pixels) * 100.0, 4),
                bbox_xywh=bbox,
            )
        )

    return stats


def audit_test_case(case: TestCasePaths, dataset_root: Path) -> CaseAuditReport:
    """Run full Phase 0 audit for a single test case."""
    logger.info("Auditing %s...", case.case_name)
    mapping: ParsedMapping = parse_component_mapping(case.json_path, case.mask_path)

    all_images = [case.cad_path, case.mask_path, *case.real_image_paths]
    image_audits = [inspect_image(img_path, dataset_root) for img_path in all_images]

    cad_info = image_audits[0]
    mask_info = image_audits[1]
    dims_match = (cad_info.width == mask_info.width) and (
        cad_info.height == mask_info.height
    )

    mask_cv = load_image_cv2(case.mask_path)
    mask_channel_audits, channels_identical = analyze_mask_channels(mask_cv)
    stencil_map, stencil_ch_idx, stencil_ch_label = extract_primary_stencil_map(mask_cv)

    mask_unique_set = set(int(v) for v in np.unique(stencil_map))
    json_stencils = {c.stencil_value for c in mapping.components}

    missing_stencils = sorted(json_stencils - mask_unique_set)
    unmapped_nonzero = sorted(v for v in (mask_unique_set - json_stencils) if v != 0)

    component_stats = compute_component_stats(stencil_map, mapping.components)

    return CaseAuditReport(
        case_name=case.case_name,
        json_mask_key=mapping.json_mask_key,
        resolved_mask_filename=mapping.resolved_mask_filename,
        mask_key_matches_filename=mapping.mask_key_matches_filename,
        mapped_component_count=len(mapping.components),
        cad_and_mask_dimensions_match=dims_match,
        mask_channels_identical=channels_identical,
        stencil_channel_index=stencil_ch_idx,
        stencil_channel_label=stencil_ch_label,
        all_json_stencils_present_in_mask=(len(missing_stencils) == 0),
        missing_json_stencils=missing_stencils,
        unmapped_nonzero_mask_stencils=unmapped_nonzero,
        images=image_audits,
        mask_channels=mask_channel_audits,
        components=component_stats,
    )


def save_audit_report(reports: list[CaseAuditReport], output_path: Path) -> None:
    """Serialize all case audit reports to a formatted JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "cases": [asdict(report) for report in reports],
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    logger.info("Saved audit report to %s", output_path)
