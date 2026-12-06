"""Phase 2 execution and ground-truth evaluation for VisionInspect AI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import cv2

from src.audit import extract_primary_stencil_map
from src.dataset_loader import (
    discover_test_cases,
    load_image_cv2,
    parse_component_mapping,
)
from src.fastener_verifier import (
    FastenerConfig,
    Phase2ComponentResult,
    verify_components_phase2,
)
from src.registration import (
    composite_rgba_alpha_aware,
    register_cad_to_real,
    save_registration_outputs,
)
from src.roi_extractor import extract_component_rois
from src.visualizer import STATUS_COLORS_BGR

logger = logging.getLogger(__name__)

# Ground truth matching docs/GROUND_TRUTH.md (unlisted components are UNVERIFIABLE)
GROUND_TRUTH_LABELS: dict[tuple[str, str], dict[int, str]] = {
    ("TestCase1", "BG_00.png"): {
        2: "PRESENT", 6: "PRESENT", 7: "PRESENT", 8: "PRESENT", 9: "PRESENT", 10: "PRESENT",
        22: "PRESENT", 23: "PRESENT", 24: "PRESENT", 25: "PRESENT", 26: "PRESENT", 32: "PRESENT",
    },
    ("TestCase1", "BG_00_TestImage.png"): {
        2: "PRESENT", 6: "PRESENT", 7: "PRESENT", 8: "PRESENT", 9: "PRESENT", 10: "ABSENT",
        22: "PRESENT", 23: "PRESENT", 24: "ABSENT", 25: "PRESENT", 26: "PRESENT", 32: "PRESENT",
    },
    ("TestCase1", "BG_00_TestImage2.png"): {
        2: "PRESENT", 6: "PRESENT", 7: "PRESENT", 8: "PRESENT", 9: "PRESENT", 10: "PRESENT",
        22: "PRESENT", 23: "PRESENT", 24: "PRESENT", 25: "PRESENT", 26: "PRESENT", 32: "PRESENT",
    },
    ("TestCase1", "BG_00_TestImage3.png"): {
        2: "PRESENT", 6: "PRESENT", 7: "PRESENT", 8: "PRESENT", 9: "PRESENT", 10: "PRESENT",
        22: "PRESENT", 23: "PRESENT", 24: "PRESENT", 25: "PRESENT", 26: "PRESENT", 32: "PRESENT",
    },
    ("TestCase2", "BG_00.png"): {
        2: "PRESENT", 15: "PRESENT", 19: "PRESENT", 28: "PRESENT", 29: "PRESENT",
        30: "ABSENT", 31: "ABSENT", 32: "PRESENT",
    },
}


def compute_classification_metrics(
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """Compute binary PRESENT/ABSENT metrics while tracking UNCERTAIN/non-binary predictions.

    Args:
        pairs: List of (gt_label, pred_status) where gt_label in {"PRESENT", "ABSENT"}.
    """
    tp = fp = tn = fn = uncertain_or_other = 0
    for gt, pred in pairs:
        if pred == "PRESENT":
            if gt == "PRESENT":
                tp += 1
            else:
                fp += 1
        elif pred == "ABSENT":
            if gt == "ABSENT":
                tn += 1
            else:
                fn += 1
        else:
            uncertain_or_other += 1

    total_gt = len(pairs)
    gt_present_count = sum(1 for gt, _ in pairs if gt == "PRESENT")
    gt_absent_count = sum(1 for gt, _ in pairs if gt == "ABSENT")
    decided = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    selective_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    selective_f1 = (
        (2 * precision * selective_recall / (precision + selective_recall))
        if (precision + selective_recall) > 0
        else 0.0
    )
    all_gt_recall = tp / gt_present_count if gt_present_count > 0 else 0.0
    all_gt_accuracy = (tp + tn) / total_gt if total_gt > 0 else 0.0
    coverage = decided / total_gt if total_gt > 0 else 0.0

    return {
        "evaluable_gt_count": total_gt,
        "gt_present_count": gt_present_count,
        "gt_absent_count": gt_absent_count,
        "decided_count": decided,
        "uncertain_or_other_count": uncertain_or_other,
        "coverage": round(coverage, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(selective_recall, 4),
        "f1_score": round(selective_f1, 4),
        "selective_precision": round(precision, 4),
        "selective_recall": round(selective_recall, 4),
        "selective_f1": round(selective_f1, 4),
        "all_gt_recall": round(all_gt_recall, 4),
        "all_gt_accuracy": round(all_gt_accuracy, 4),
    }


def _render_phase2_annotated_real(
    real_bgr: Any,
    results: list[Phase2ComponentResult],
) -> Any:
    """Render real image with Phase 2 bounding boxes, scores, and status legend."""
    canvas = real_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(h, w) // 800)
    font_scale = max(0.50, min(h, w) / 2300.0)
    ordered = sorted(results, key=lambda r: r.pixel_area, reverse=True)

    counts: dict[str, int] = {k: 0 for k in STATUS_COLORS_BGR}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1

    for r in ordered:
        if r.status == "OCCLUDED_IN_CAD_VIEW" or r.projected_bbox_xywh is None:
            continue
        x, y, bw, bh = r.projected_bbox_xywh
        color = STATUS_COLORS_BGR[r.status]
        cv2.rectangle(canvas, (x, y), (x + bw - 1, y + bh - 1), color, thickness)
        score_str = f" ({r.heuristic_score:.2f})" if r.heuristic_score is not None else ""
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

    # Bottom legend
    legend_h = max(90, h // 22)
    panel = canvas[:legend_h, :, :].copy()
    panel[:] = 30
    x_cursor = 30
    y_center = legend_h // 2 + 8
    for label, color in STATUS_COLORS_BGR.items():
        box_sz = max(20, legend_h // 3)
        y_box = (legend_h - box_sz) // 2
        cv2.rectangle(panel, (x_cursor, y_box), (x_cursor + box_sz, y_box + box_sz), color, -1)
        text = f"{label}: {counts.get(label, 0)}"
        cv2.putText(
            panel,
            text,
            (x_cursor + box_sz + 12, y_center),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.55, w / 4200.0),
            (245, 245, 245),
            max(1, w // 2000),
            cv2.LINE_AA,
        )
        (tw, _), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, max(0.55, w / 4200.0), max(1, w // 2000)
        )
        x_cursor += box_sz + tw + 48
    return cv2.vconcat([canvas, panel])


def run_phase2_evaluation(
    dataset_root: Path,
    output_root: Path,
    fastener_cfg: FastenerConfig | None = None,
) -> dict[str, Any]:
    """Run Phase 2 verification on all samples and evaluate against documented ground truth."""
    cfg = fastener_cfg or FastenerConfig()
    cases = discover_test_cases(dataset_root)

    all_gt_pairs: list[tuple[str, str]] = []
    by_category_pairs: dict[str, list[tuple[str, str]]] = {}
    per_sample_eval: list[dict[str, Any]] = []

    for case in cases:
        mapping = parse_component_mapping(case.json_path, case.mask_path)
        cad_raw = load_image_cv2(case.cad_path)
        mask_raw = load_image_cv2(case.mask_path)
        stencil_map, _, _ = extract_primary_stencil_map(mask_raw)
        cad_bgr, _ = composite_rgba_alpha_aware(cad_raw)

        for real_path in case.real_image_paths:
            sample_out = output_root / case.case_name / real_path.stem
            real_raw = load_image_cv2(real_path)
            real_bgr, real_alpha_info = composite_rgba_alpha_aware(real_raw)

            reg_result = register_cad_to_real(cad_bgr, real_bgr, stencil_map)
            save_registration_outputs(reg_result, sample_out)

            real_h, real_w = real_bgr.shape[:2]
            rois = extract_component_rois(
                stencil_map=stencil_map,
                components=mapping.components,
                transform_3x3=reg_result.matrix_3x3,
                real_wh=(real_w, real_h),
                registration_success=reg_result.metrics.success,
            )
            warped_cad = cv2.warpPerspective(cad_bgr, reg_result.matrix_3x3, (real_w, real_h))
            results = verify_components_phase2(
                warped_cad_bgr=warped_cad,
                real_bgr=real_bgr,
                rois=rois,
                registration_success=reg_result.metrics.success,
                registration_grad_ncc=reg_result.metrics.gradient_ncc,
                non_opaque_alpha_mask=real_alpha_info.non_opaque_mask,
                config=cfg,
            )

            cv2.imwrite(
                str(sample_out / "annotated_real.png"),
                _render_phase2_annotated_real(real_bgr, results),
            )

            gt_map = GROUND_TRUTH_LABELS.get((case.case_name, real_path.name), {})
            sample_pairs: list[tuple[str, str]] = []
            mismatches: list[dict[str, Any]] = []

            for res in results:
                gt_label = gt_map.get(res.stencil_value, "UNVERIFIABLE")
                if gt_label in ("PRESENT", "ABSENT"):
                    sample_pairs.append((gt_label, res.status))
                    all_gt_pairs.append((gt_label, res.status))
                    by_category_pairs.setdefault(res.category, []).append((gt_label, res.status))
                    if res.status != gt_label:
                        mismatches.append(
                            {
                                "stencil_value": res.stencil_value,
                                "name": res.name,
                                "category": res.category,
                                "ground_truth": gt_label,
                                "predicted": res.status,
                                "heuristic_score": res.heuristic_score,
                                "reason": res.reason,
                            }
                        )

            sample_metrics = compute_classification_metrics(sample_pairs)
            sample_report = {
                "case_name": case.case_name,
                "real_image": real_path.name,
                "registration": reg_result.metrics.to_dict(),
                "evaluation": sample_metrics,
                "mismatches": mismatches,
                "components": [r.to_dict() for r in results],
            }
            with (sample_out / "inspection_report.json").open("w", encoding="utf-8") as handle:
                json.dump(sample_report, handle, indent=2)

            per_sample_eval.append(
                {
                    "case_name": case.case_name,
                    "real_image": real_path.name,
                    "metrics": sample_metrics,
                    "mismatches": mismatches,
                }
            )
            logger.info(
                "%s / %s -> P=%.3f R=%.3f F1=%.3f (FP=%d FN=%d UNC=%d)",
                case.case_name,
                real_path.name,
                sample_metrics["precision"],
                sample_metrics["recall"],
                sample_metrics["f1_score"],
                sample_metrics["false_positives"],
                sample_metrics["false_negatives"],
                sample_metrics["uncertain_or_other_count"],
            )

    overall_metrics = compute_classification_metrics(all_gt_pairs)
    category_metrics = {
        cat: compute_classification_metrics(pairs)
        for cat, pairs in sorted(by_category_pairs.items())
    }

    summary = {
        "overall": overall_metrics,
        "by_category": category_metrics,
        "by_sample": per_sample_eval,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Phase 2 evaluation."""
    parser = argparse.ArgumentParser(
        description="VisionInspect AI Phase 2: Fastener Verification & Ground-Truth Evaluation"
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/AI_sample_CAD"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/phase2"))
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        summary = run_phase2_evaluation(args.dataset_root, args.output_root)
        logger.info("OVERALL Phase 2 Metrics: %s", summary["overall"])
        return 0
    except Exception:
        logger.exception("Phase 2 evaluation failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
