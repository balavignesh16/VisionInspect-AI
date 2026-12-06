"""Report generation utilities (JSON, CSV, and image exports) for VisionInspect AI."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

KNOWN_LIMITATIONS: list[str] = [
    "Heuristic scores are normalized multi-cue evidence scores in [0.0, 1.0], not calibrated statistical probabilities.",
    "Components with 0 pixels in the CAD mask are classified as OCCLUDED_IN_CAD_VIEW and cannot be verified from a single camera view.",
    "Components below the configured low-visibility pixel threshold are classified as LOW_VISIBILITY.",
    "Thin metallic washers on matching metallic plates may experience reduced recall under affine-only registration or low local contrast.",
    "Failed registration classifies inspectable components as UNCERTAIN rather than ABSENT.",
]


def build_inspection_report_payload(
    sample_name: str,
    case_name: str,
    registration_metrics: dict[str, Any],
    components: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build a complete, timestamped JSON-serializable inspection report."""
    status_counts: dict[str, int] = {}
    for comp in components:
        st = str(comp["status"])
        status_counts[st] = status_counts.get(st, 0) + 1

    return {
        "sample_name": sample_name,
        "case_name": case_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_mapped_components": len(components),
        "status_counts": status_counts,
        "config": config,
        "registration_metrics": registration_metrics,
        "limitations": KNOWN_LIMITATIONS,
        "components": components,
    }


def report_to_json_bytes(report_payload: dict[str, Any]) -> bytes:
    """Serialize report dictionary to formatted UTF-8 JSON bytes."""
    return json.dumps(report_payload, indent=2).encode("utf-8")


def report_to_csv_bytes(report_payload: dict[str, Any]) -> bytes:
    """Serialize component-wise inspection results to UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "sample_name",
            "case_name",
            "timestamp_utc",
            "stencil_value",
            "component_name",
            "category",
            "pixel_area",
            "visibility_status",
            "detection_status",
            "heuristic_score_not_probability",
            "evidence_quality",
            "registration_success",
            "registration_gradient_ncc",
            "reason",
        ]
    )

    reg = report_payload.get("registration_metrics", {})
    reg_ok = reg.get("success", False)
    reg_ncc = reg.get("gradient_ncc", 0.0)
    sample_name = report_payload.get("sample_name", "")
    case_name = report_payload.get("case_name", "")
    ts = report_payload.get("timestamp_utc", "")

    for c in report_payload.get("components", []):
        area = int(c.get("pixel_area", 0))
        vis = (
            "OCCLUDED_IN_CAD_VIEW"
            if area == 0
            else (
                "LOW_VISIBILITY"
                if c.get("status") == "LOW_VISIBILITY"
                else "INSPECTABLE"
            )
        )
        writer.writerow(
            [
                sample_name,
                case_name,
                ts,
                c.get("stencil_value"),
                c.get("name"),
                c.get("category"),
                area,
                vis,
                c.get("status"),
                c.get("heuristic_score"),
                c.get("evidence_quality"),
                reg_ok,
                reg_ncc,
                c.get("reason"),
            ]
        )
    return buf.getvalue().encode("utf-8")


def encode_bgr_to_png_bytes(image_bgr: np.ndarray) -> bytes:
    """Encode an OpenCV BGR image to PNG bytes for Streamlit download buttons."""
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    return encoded.tobytes()
