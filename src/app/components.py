"""Engine integration, caching helpers, ROI cropping, and upload validation for Streamlit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.audit import ComponentAreaStats, compute_component_stats, extract_primary_stencil_map
from src.dataset_loader import (
    TestCasePaths,
    discover_test_cases,
    load_image_cv2,
    parse_component_mapping,
)
from src.evaluation import _render_phase2_annotated_real
from src.fastener_verifier import (
    FastenerConfig,
    Phase2ComponentResult,
    verify_components_phase2,
)
from src.registration import (
    RegistrationResult,
    composite_rgba_alpha_aware,
    register_cad_to_real,
    save_registration_outputs,
)
from src.roi_extractor import ComponentROI, extract_component_rois
from src.visualizer import STATUS_COLORS_BGR
from src.visualize import colorize_stencil_map, create_cad_overlay
from src.washer_verifier import WasherConfig
from src.app.report_generator import build_inspection_report_payload


@dataclass
class InspectionBundle:
    """Complete inspection result bundle for UI display and export."""

    case_name: str
    sample_name: str
    report_payload: dict[str, Any]
    transform_matrix: list[list[float]]
    cad_display_rgb: np.ndarray
    real_display_rgb: np.ndarray
    cad_seg_overlay_display_rgb: np.ndarray
    annotated_cad_display_rgb: np.ndarray
    annotated_real_display_rgb: np.ndarray
    reg_overlay_display_rgb: np.ndarray
    feature_match_display_rgb: np.ndarray
    reg_diff_display_rgb: np.ndarray
    annotated_cad_full_bgr: np.ndarray
    annotated_real_full_bgr: np.ndarray
    reg_overlay_full_bgr: np.ndarray
    cad_full_bgr: np.ndarray
    real_full_bgr: np.ndarray
    stencil_map: np.ndarray
    rois: list[ComponentROI]
    results: list[Phase2ComponentResult]


def list_available_samples(
    dataset_root: Path,
) -> dict[str, list[tuple[str, TestCasePaths, Path]]]:
    """Return mapping of case_name -> list of (real_filename, case_paths, real_path)."""
    cases = discover_test_cases(dataset_root)
    grouped: dict[str, list[tuple[str, TestCasePaths, Path]]] = {}
    for case in cases:
        grouped[case.case_name] = [
            (rp.name, case, rp) for rp in case.real_image_paths
        ]
    return grouped


def resize_for_display(image_bgr: np.ndarray, max_width: int = 1280) -> np.ndarray:
    """Downscale BGR image for responsive UI rendering and convert to RGB."""
    h, w = image_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(image_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = image_bgr
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def _render_phase2_annotated_cad(
    cad_bgr: np.ndarray,
    results: list[Phase2ComponentResult],
) -> np.ndarray:
    """Render CAD image with status-colored component bounding boxes."""
    canvas = cad_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(h, w) // 900)
    font_scale = max(0.48, min(h, w) / 2400.0)

    ordered = sorted(results, key=lambda r: r.pixel_area, reverse=True)
    for r in ordered:
        if r.cad_bbox_xywh is None or r.status == "OCCLUDED_IN_CAD_VIEW":
            continue
        x, y, bw, bh = r.cad_bbox_xywh
        color = STATUS_COLORS_BGR.get(r.status, (150, 150, 150))
        cv2.rectangle(canvas, (x, y), (x + bw - 1, y + bh - 1), color, thickness)
        cv2.putText(
            canvas,
            f"{r.stencil_value}:{r.name}",
            (x + 4, max(24, y + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


def run_inspection_bundle(
    case_name: str,
    cad_path: Path,
    mask_path: Path,
    json_path: Path,
    real_path: Path,
    output_root: Path,
    min_visible_area_px: int = 150,
    present_threshold: float = 0.52,
    absent_threshold: float = 0.34,
    washer_present_threshold: float = 0.50,
    washer_absent_threshold: float = 0.32,
) -> InspectionBundle:
    """Execute the existing VisionInspect CV engine for one CAD/real pair."""
    mapping = parse_component_mapping(json_path, mask_path)
    cad_raw = load_image_cv2(cad_path)
    real_raw = load_image_cv2(real_path)
    mask_raw = load_image_cv2(mask_path)

    stencil_map, stencil_ch_idx, stencil_ch_label = extract_primary_stencil_map(mask_raw)
    cad_bgr, _ = composite_rgba_alpha_aware(cad_raw)
    real_bgr, real_alpha_info = composite_rgba_alpha_aware(real_raw)

    reg_result: RegistrationResult = register_cad_to_real(cad_bgr, real_bgr, stencil_map)
    sample_out = output_root / case_name / real_path.stem
    save_registration_outputs(reg_result, sample_out)

    real_h, real_w = real_bgr.shape[:2]
    rois = extract_component_rois(
        stencil_map=stencil_map,
        components=mapping.components,
        transform_3x3=reg_result.matrix_3x3,
        real_wh=(real_w, real_h),
        registration_success=reg_result.metrics.success,
        min_visible_area_px=min_visible_area_px,
    )

    warped_cad_bgr = cv2.warpPerspective(
        cad_bgr, reg_result.matrix_3x3, (real_w, real_h)
    )
    fastener_cfg = FastenerConfig(
        present_threshold=present_threshold,
        absent_threshold=absent_threshold,
    )
    washer_cfg = WasherConfig(
        present_threshold=washer_present_threshold,
        absent_threshold=washer_absent_threshold,
    )
    results = verify_components_phase2(
        warped_cad_bgr=warped_cad_bgr,
        real_bgr=real_bgr,
        rois=rois,
        registration_success=reg_result.metrics.success,
        registration_grad_ncc=reg_result.metrics.gradient_ncc,
        non_opaque_alpha_mask=real_alpha_info.non_opaque_mask,
        config=fastener_cfg,
        washer_config=washer_cfg,
    )

    # Generate CAD segmentation overlay reusing Phase 0 deterministic colorizer
    comp_stats: list[ComponentAreaStats] = compute_component_stats(
        stencil_map, mapping.components
    )
    color_mask = colorize_stencil_map(stencil_map, comp_stats)
    cad_seg_overlay_bgr = create_cad_overlay(cad_bgr, stencil_map, color_mask)

    annotated_cad_bgr = _render_phase2_annotated_cad(cad_bgr, results)
    annotated_real_bgr = _render_phase2_annotated_real(real_bgr, results)

    sample_out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sample_out / "annotated_cad.png"), annotated_cad_bgr)
    cv2.imwrite(str(sample_out / "annotated_real.png"), annotated_real_bgr)

    cfg_dict = {
        "min_visible_area_px": min_visible_area_px,
        "present_threshold": present_threshold,
        "absent_threshold": absent_threshold,
        "washer_present_threshold": washer_present_threshold,
        "washer_absent_threshold": washer_absent_threshold,
        "stencil_channel_index": stencil_ch_idx,
        "stencil_channel_label": stencil_ch_label,
    }
    report_payload = build_inspection_report_payload(
        sample_name=real_path.name,
        case_name=case_name,
        registration_metrics=reg_result.metrics.to_dict(),
        components=[r.to_dict() for r in results],
        config=cfg_dict,
    )
    with (sample_out / "inspection_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    return InspectionBundle(
        case_name=case_name,
        sample_name=real_path.name,
        report_payload=report_payload,
        transform_matrix=reg_result.matrix_3x3.tolist(),
        cad_display_rgb=resize_for_display(cad_bgr),
        real_display_rgb=resize_for_display(real_bgr),
        cad_seg_overlay_display_rgb=resize_for_display(cad_seg_overlay_bgr),
        annotated_cad_display_rgb=resize_for_display(annotated_cad_bgr),
        annotated_real_display_rgb=resize_for_display(annotated_real_bgr),
        reg_overlay_display_rgb=resize_for_display(reg_result.overlay_image),
        feature_match_display_rgb=resize_for_display(reg_result.feature_match_image),
        reg_diff_display_rgb=resize_for_display(reg_result.difference_image),
        annotated_cad_full_bgr=annotated_cad_bgr,
        annotated_real_full_bgr=annotated_real_bgr,
        reg_overlay_full_bgr=reg_result.overlay_image,
        cad_full_bgr=cad_bgr,
        real_full_bgr=real_bgr,
        stencil_map=stencil_map,
        rois=rois,
        results=results,
    )


def extract_component_roi_crops(
    bundle: InspectionBundle,
    stencil_value: int,
    pad_px: int = 24,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Extract (cad_roi_rgb, real_roi_rgb, mask_roi_rgb) for Component Detail view."""
    roi_map = {r.stencil_value: r for r in bundle.rois}
    res_map = {r.stencil_value: r for r in bundle.results}
    roi = roi_map.get(stencil_value)
    res = res_map.get(stencil_value)
    if roi is None or res is None:
        return None, None, None

    cad_crop = None
    mask_crop = None
    if res.cad_bbox_xywh is not None:
        x, y, w, h = res.cad_bbox_xywh
        ch, cw = bundle.cad_full_bgr.shape[:2]
        x0, y0 = max(0, x - pad_px), max(0, y - pad_px)
        x1, y1 = min(cw, x + w + pad_px), min(ch, y + h + pad_px)
        cad_crop = cv2.cvtColor(bundle.cad_full_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        bin_mask = np.where(bundle.stencil_map[y0:y1, x0:x1] == stencil_value, 255, 0).astype(
            np.uint8
        )
        mask_crop = cv2.cvtColor(bin_mask, cv2.COLOR_GRAY2RGB)

    real_crop = None
    if res.projected_bbox_xywh is not None:
        rx, ry, rw, rh = res.projected_bbox_xywh
        rh_img, rw_img = bundle.real_full_bgr.shape[:2]
        rx0, ry0 = max(0, rx - pad_px), max(0, ry - pad_px)
        rx1, ry1 = min(rw_img, rx + rw + pad_px), min(rh_img, ry + rh + pad_px)
        real_crop = cv2.cvtColor(
            bundle.real_full_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2RGB
        )

    return cad_crop, real_crop, mask_crop


def validate_custom_upload(
    real_bytes: bytes | None,
    cad_bytes: bytes | None,
    mask_bytes: bytes | None,
    json_bytes: bytes | None,
) -> tuple[bool, list[str], list[str]]:
    """Validate uploaded custom dataset files without writing or crashing."""
    errors: list[str] = []
    warnings: list[str] = []

    if not real_bytes:
        errors.append("Missing required Real Image file.")
    if not cad_bytes:
        errors.append("Missing required CAD Reference Image file.")
    if not mask_bytes:
        errors.append("Missing required Segmentation Mask file.")
    if not json_bytes:
        errors.append("Missing required Component Mapping JSON file.")
    if errors:
        return False, errors, warnings

    def _decode(raw: bytes, label: str) -> np.ndarray | None:
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is None:
            errors.append(f"Invalid or unsupported image format for {label}.")
        return img

    real_img = _decode(real_bytes, "Real Image")
    cad_img = _decode(cad_bytes, "CAD Image")
    mask_img = _decode(mask_bytes, "Segmentation Mask")

    parsed_json: dict[str, Any] | None = None
    try:
        parsed_json = json.loads(json_bytes.decode("utf-8"))
        if not isinstance(parsed_json, dict) or not parsed_json:
            errors.append("JSON mapping must be a non-empty JSON object.")
            parsed_json = None
    except Exception as exc:
        errors.append(f"Invalid JSON mapping file: {exc}")

    if cad_img is not None and mask_img is not None:
        if cad_img.shape[:2] != mask_img.shape[:2]:
            errors.append(
                f"CAD dimensions ({cad_img.shape[1]}x{cad_img.shape[0]}) do not match "
                f"Mask dimensions ({mask_img.shape[1]}x{mask_img.shape[0]})."
            )

    stencil_map: np.ndarray | None = None
    if mask_img is not None:
        try:
            stencil_map, _, ch_label = extract_primary_stencil_map(mask_img)
            warnings.append(f"Mask stencil values detected in channel '{ch_label}'.")
        except ValueError as exc:
            errors.append(f"Unsupported mask channel encoding: {exc}")

    if parsed_json is not None and stencil_map is not None:
        key = next(iter(parsed_json.keys()))
        entries = parsed_json[key]
        if not isinstance(entries, list) or not entries:
            errors.append(f"JSON key '{key}' must contain a non-empty list of components.")
        else:
            try:
                json_stencils = {int(item["StencilValue"]) for item in entries}
                for item in entries:
                    if "Name" not in item or "StencilValue" not in item:
                        raise KeyError("Each component entry requires 'Name' and 'StencilValue'.")
                mask_stencils = {int(v) for v in np.unique(stencil_map) if v != 0}
                overlap = json_stencils & mask_stencils
                if not overlap:
                    errors.append(
                        "No JSON StencilValue IDs match any non-zero pixel in the segmentation mask."
                    )
            except Exception as exc:
                errors.append(f"Invalid component entry in JSON: {exc}")

    return len(errors) == 0, errors, warnings
