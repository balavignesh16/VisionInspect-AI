"""End-to-end Phase 1 CAD-to-real inspection pipeline for VisionInspect AI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from src.audit import extract_primary_stencil_map
from src.component_verifier import ComponentVerificationResult, verify_components
from src.dataset_loader import (
    discover_test_cases,
    load_image_cv2,
    parse_component_mapping,
)
from src.registration import (
    composite_rgba_alpha_aware,
    register_cad_to_real,
    save_registration_outputs,
)
from src.roi_extractor import extract_component_rois
from src.visualizer import save_inspection_visuals

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InspectionConfig:
    """Configurable thresholds and parameters for Phase 1 inspection."""

    min_visible_area_px: int = 150
    roi_padding_px: int = 40
    roi_padding_ratio: float = 0.25
    working_max_width: int = 1000
    min_gradient_ncc: float = 0.25
    present_threshold: float = 0.50
    absent_threshold: float = 0.30


def inspect_single_pair(
    case_name: str,
    cad_path: Path,
    mask_path: Path,
    json_path: Path,
    real_path: Path,
    output_dir: Path,
    config: InspectionConfig,
) -> dict[str, Any]:
    """Run full Phase 1 registration, ROI projection, verification, and export for one real image."""
    mapping = parse_component_mapping(json_path, mask_path)
    cad_raw = load_image_cv2(cad_path)
    real_raw = load_image_cv2(real_path)
    mask_raw = load_image_cv2(mask_path)
    stencil_map, stencil_ch_idx, stencil_ch_label = extract_primary_stencil_map(mask_raw)

    # Alpha-aware compositing while preserving original RGBA arrays
    cad_bgr, cad_alpha_info = composite_rgba_alpha_aware(cad_raw)
    real_bgr, real_alpha_info = composite_rgba_alpha_aware(real_raw)

    reg_result = register_cad_to_real(
        cad_bgr,
        real_bgr,
        stencil_map,
        working_max_width=config.working_max_width,
        min_gradient_ncc=config.min_gradient_ncc,
    )
    save_registration_outputs(reg_result, output_dir)

    real_h, real_w = real_bgr.shape[:2]
    rois = extract_component_rois(
        stencil_map=stencil_map,
        components=mapping.components,
        transform_3x3=reg_result.matrix_3x3,
        real_wh=(real_w, real_h),
        registration_success=reg_result.metrics.success,
        min_visible_area_px=config.min_visible_area_px,
        roi_padding_px=config.roi_padding_px,
        roi_padding_ratio=config.roi_padding_ratio,
    )

    warped_cad_bgr = cv2.warpPerspective(
        cad_bgr, reg_result.matrix_3x3, (real_w, real_h)
    )
    results: list[ComponentVerificationResult] = verify_components(
        warped_cad_bgr=warped_cad_bgr,
        real_bgr=real_bgr,
        rois=rois,
        registration_success=reg_result.metrics.success,
        non_opaque_alpha_mask=real_alpha_info.non_opaque_mask,
        present_threshold=config.present_threshold,
        absent_threshold=config.absent_threshold,
    )

    save_inspection_visuals(cad_bgr, real_bgr, rois, results, output_dir)

    status_counts: dict[str, int] = {}
    for res in results:
        status_counts[res.status] = status_counts.get(res.status, 0) + 1

    report: dict[str, Any] = {
        "case_name": case_name,
        "real_image": real_path.name,
        "cad_image": cad_path.name,
        "mask_image": mask_path.name,
        "stencil_channel": {"index": stencil_ch_idx, "label": stencil_ch_label},
        "config": {
            "min_visible_area_px": config.min_visible_area_px,
            "roi_padding_px": config.roi_padding_px,
            "roi_padding_ratio": config.roi_padding_ratio,
            "present_threshold": config.present_threshold,
            "absent_threshold": config.absent_threshold,
        },
        "alpha_handling": {
            "cad_has_alpha": cad_alpha_info.has_alpha,
            "real_has_alpha": real_alpha_info.has_alpha,
            "real_non_opaque_pixels": real_alpha_info.non_opaque_pixels,
            "real_zero_alpha_pixels": real_alpha_info.zero_alpha_pixels,
            "real_composited": real_alpha_info.composited,
        },
        "registration": reg_result.metrics.to_dict(),
        "status_counts": status_counts,
        "components": [r.to_dict() for r in results],
    }

    report_path = output_dir / "inspection_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    logger.info(
        "%s / %s: reg=%s (%s, grad_ncc=%.3f) | counts=%s",
        case_name,
        real_path.name,
        reg_result.metrics.success,
        reg_result.metrics.method_used,
        reg_result.metrics.gradient_ncc,
        status_counts,
    )
    return report


def run_phase1(
    dataset_root: Path,
    output_root: Path,
    config: InspectionConfig | None = None,
) -> list[dict[str, Any]]:
    """Run Phase 1 inspection across all discovered test cases and real images."""
    cfg = config or InspectionConfig()
    cases = discover_test_cases(dataset_root)
    all_reports: list[dict[str, Any]] = []

    for case in cases:
        for real_path in case.real_image_paths:
            sample_out = output_root / case.case_name / real_path.stem
            report = inspect_single_pair(
                case_name=case.case_name,
                cad_path=case.cad_path,
                mask_path=case.mask_path,
                json_path=case.json_path,
                real_path=real_path,
                output_dir=sample_out,
                config=cfg,
            )
            all_reports.append(report)

    summary_path = output_root / "inspection_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump({"samples": all_reports}, handle, indent=2)
    return all_reports


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Phase 1 inspection pipeline."""
    parser = argparse.ArgumentParser(
        description="VisionInspect AI Phase 1: Registration & ROI Verification"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/AI_sample_CAD"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/phase1"),
    )
    parser.add_argument(
        "--min-visible-area",
        type=int,
        default=150,
        help="Provisional minimum pixel area for inspectable components",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        cfg = InspectionConfig(min_visible_area_px=args.min_visible_area)
        run_phase1(args.dataset_root, args.output_root, cfg)
        return 0
    except Exception:
        logger.exception("Phase 1 pipeline failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
