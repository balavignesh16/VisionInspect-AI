"""Unit tests for VisionInspect AI Phase 0 dataset audit and visualization."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.audit import (
    analyze_mask_channels,
    audit_test_case,
    extract_primary_stencil_map,
)
from src.dataset_loader import discover_test_cases, parse_component_mapping
from src.visualize import deterministic_bgr_color


class TestPhase0Audit(unittest.TestCase):
    """Tests for dataset loading, mask channel inspection, and deterministic colors."""

    def test_deterministic_bgr_color_stability(self) -> None:
        self.assertEqual(deterministic_bgr_color(0), (0, 0, 0))
        c1 = deterministic_bgr_color(7)
        c2 = deterministic_bgr_color(7)
        self.assertEqual(c1, c2)
        self.assertNotEqual(deterministic_bgr_color(7), deterministic_bgr_color(8))

    def test_extract_primary_stencil_map_single_active_channel(self) -> None:
        mask = np.zeros((10, 10, 3), dtype=np.uint8)
        mask[2:5, 2:5, 2] = 12  # Red channel only (BGR index 2)
        audits, identical = analyze_mask_channels(mask)
        self.assertFalse(identical)
        self.assertEqual(audits[0].unique_values, [0])
        self.assertEqual(audits[2].unique_values, [0, 12])

        stencil_map, ch_idx, ch_label = extract_primary_stencil_map(mask)
        self.assertEqual(ch_idx, 2)
        self.assertEqual(ch_label, "R")
        self.assertEqual(int(stencil_map[3, 3]), 12)

    def test_parse_component_mapping_handles_mismatched_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            json_path = tmp / "0000.json"
            mask_path = tmp / "Mask_00_00.bmp"
            json_path.write_text(
                json.dumps(
                    {
                        "0000_00.bmp": [
                            {"NodeId": 0, "Name": "Box", "StencilValue": 1},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            mask_path.write_bytes(b"")
            parsed = parse_component_mapping(json_path, mask_path)
            self.assertFalse(parsed.mask_key_matches_filename)
            self.assertEqual(parsed.json_mask_key, "0000_00.bmp")
            self.assertEqual(parsed.resolved_mask_filename, "Mask_00_00.bmp")
            self.assertEqual(len(parsed.components), 1)
            self.assertEqual(parsed.components[0].name, "Box")

    def test_real_dataset_audit_expectations(self) -> None:
        dataset_root = Path("data/raw/AI_sample_CAD")
        if not dataset_root.exists():
            self.skipTest("data/raw/AI_sample_CAD not present")

        cases = discover_test_cases(dataset_root)
        self.assertEqual(len(cases), 2)

        reports = [audit_test_case(c, dataset_root) for c in cases]
        by_name = {r.case_name: r for r in reports}

        tc1 = by_name["TestCase1"]
        self.assertEqual(tc1.mapped_component_count, 32)
        self.assertTrue(tc1.cad_and_mask_dimensions_match)
        self.assertFalse(tc1.mask_channels_identical)
        self.assertEqual(tc1.stencil_channel_label, "R")
        self.assertEqual(tc1.missing_json_stencils, [29, 30, 31])

        tc2 = by_name["TestCase2"]
        self.assertEqual(tc2.mapped_component_count, 32)
        self.assertFalse(tc2.mask_key_matches_filename)
        self.assertEqual(tc2.json_mask_key, "0000_00.bmp")
        self.assertTrue(tc2.cad_and_mask_dimensions_match)
        self.assertFalse(tc2.mask_channels_identical)
        self.assertEqual(tc2.stencil_channel_label, "R")
        self.assertEqual(len(tc2.missing_json_stencils), 10)


if __name__ == "__main__":
    unittest.main()
