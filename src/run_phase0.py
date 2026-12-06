"""CLI entry point for VisionInspect AI Phase 0 dataset audit and visualization."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.audit import CaseAuditReport, audit_test_case, save_audit_report
from src.dataset_loader import discover_test_cases
from src.visualize import generate_case_visualizations

logger = logging.getLogger(__name__)


def run_phase0(dataset_root: Path, output_root: Path) -> list[CaseAuditReport]:
    """Execute full Phase 0 audit and visualization pipeline."""
    cases = discover_test_cases(dataset_root)
    reports: list[CaseAuditReport] = []

    for case in cases:
        report = audit_test_case(case, dataset_root)
        reports.append(report)
        generate_case_visualizations(case, report.components, output_root)

    save_audit_report(reports, output_root / "audit_report.json")
    return reports


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run Phase 0."""
    parser = argparse.ArgumentParser(
        description="VisionInspect AI Phase 0: Dataset Audit & Visualization"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/AI_sample_CAD"),
        help="Path to extracted AI_sample_CAD directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/phase0"),
        help="Directory where Phase 0 artifacts will be written",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        reports = run_phase0(args.dataset_root, args.output_root)
        for report in reports:
            logger.info(
                "%s: %d components mapped | dims_match=%s | mask_channels_identical=%s | all_stencils_present=%s",
                report.case_name,
                report.mapped_component_count,
                report.cad_and_mask_dimensions_match,
                report.mask_channels_identical,
                report.all_json_stencils_present_in_mask,
            )
        return 0
    except Exception:
        logger.exception("Phase 0 pipeline failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
