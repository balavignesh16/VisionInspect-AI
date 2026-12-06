"""Unit tests for VisionInspect AI Phase 1 registration, ROI extraction, and verification."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.component_verifier import verify_components
from src.dataset_loader import ComponentSpec
from src.inspection_pipeline import InspectionConfig, inspect_single_pair
from src.registration import composite_rgba_alpha_aware, register_cad_to_real
from src.roi_extractor import extract_component_rois


class TestPhase1Pipeline(unittest.TestCase):
    """Tests for Phase 1 modules and edge-case safety guarantees."""

    def test_alpha_aware_compositing_preserves_original_rgba(self) -> None:
        rgba = np.full((20, 20, 4), (10, 20, 30, 255), dtype=np.uint8)
        rgba[5:10, 5:10, 3] = 0
        snapshot = rgba.copy()

        bgr, info = composite_rgba_alpha_aware(rgba, bg_color=(128, 128, 128))
        self.assertTrue(np.array_equal(rgba, snapshot))
        self.assertTrue(info.has_alpha)
        self.assertTrue(info.composited)
        self.assertEqual(info.zero_alpha_pixels, 25)
        self.assertEqual(bgr.shape, (20, 20, 3))
        self.assertTrue(np.all(bgr[6, 6] == 128))

    def test_registration_failure_produces_uncertain_never_absent(self) -> None:
        cad = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.rectangle(cad, (40, 40), (160, 160), (200, 120, 50), -1)
        stencil = np.zeros((200, 200), dtype=np.uint8)
        stencil[40:160, 40:160] = 1

        # Completely blank real image -> registration must fail
        real = np.zeros((200, 200, 3), dtype=np.uint8)
        reg = register_cad_to_real(cad, real, stencil, min_gradient_ncc=0.25)
        self.assertFalse(reg.metrics.success)

        comps = (
            ComponentSpec(node_id=0, name="Box", stencil_value=1),
            ComponentSpec(node_id=0, name="HiddenBolt", stencil_value=2),
        )
        rois = extract_component_rois(
            stencil, comps, reg.matrix_3x3, (200, 200), reg.metrics.success, min_visible_area_px=150
        )
        results = verify_components(cad, real, rois, reg.metrics.success)
        by_name = {r.name: r for r in results}
        self.assertEqual(by_name["Box"].status, "UNCERTAIN")
        self.assertEqual(by_name["HiddenBolt"].status, "OCCLUDED_IN_CAD_VIEW")

    def test_roi_projection_zero_pixel_and_low_visibility(self) -> None:
        stencil = np.zeros((300, 300), dtype=np.uint8)
        stencil[50:150, 50:150] = 1   # 10,000 px -> INSPECTABLE
        stencil[200:210, 200:210] = 2 # 100 px -> LOW_VISIBILITY (<150)

        comps = (
            ComponentSpec(node_id=0, name="MainPlate", stencil_value=1),
            ComponentSpec(node_id=0, name="TinyWasher", stencil_value=2),
            ComponentSpec(node_id=0, name="OccludedNut", stencil_value=3),
        )
        shift = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 10.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rois = extract_component_rois(
            stencil, comps, shift, (300, 300), registration_success=True,
            min_visible_area_px=150, roi_padding_px=10, roi_padding_ratio=0.0,
        )
        by_name = {r.name: r for r in rois}
        self.assertEqual(by_name["MainPlate"].visibility_status, "INSPECTABLE")
        self.assertEqual(by_name["MainPlate"].projected_bbox_xywh, (70, 60, 100, 100))
        self.assertEqual(by_name["MainPlate"].expanded_bbox_xywh, (60, 50, 120, 120))
        self.assertEqual(by_name["TinyWasher"].visibility_status, "LOW_VISIBILITY")
        self.assertEqual(by_name["OccludedNut"].visibility_status, "OCCLUDED_IN_CAD_VIEW")

    def test_json_report_generation_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            cad = np.zeros((240, 240, 4), dtype=np.uint8)
            cad[:, :, 3] = 255
            cv2.rectangle(cad, (40, 40), (200, 200), (180, 90, 40, 255), -1)
            cv2.circle(cad, (120, 120), 25, (40, 190, 220, 255), -1)

            real = np.full((240, 240, 4), (150, 150, 150, 255), dtype=np.uint8)
            cv2.rectangle(real, (45, 42), (205, 202), (110, 110, 110, 255), -1)
            cv2.circle(real, (125, 122), 25, (190, 190, 190, 255), -1)

            mask = np.zeros((240, 240, 3), dtype=np.uint8)
            stencil_plane = np.zeros((240, 240), dtype=np.uint8)
            stencil_plane[40:200, 40:200] = 1
            cv2.circle(stencil_plane, (120, 120), 25, 2, -1)
            mask[:, :, 2] = stencil_plane

            cad_p = tmp / "FG_00.png"
            real_p = tmp / "BG_00.png"
            mask_p = tmp / "Mask_00_00.bmp"
            json_p = tmp / "0000.json"
            out_p = tmp / "out"

            cv2.imwrite(str(cad_p), cad)
            cv2.imwrite(str(real_p), real)
            cv2.imwrite(str(mask_p), mask)
            json_p.write_text(
                json.dumps(
                    {
                        "Mask_00_00.bmp": [
                            {"NodeId": 0, "Name": "Plate", "StencilValue": 1},
                            {"NodeId": 0, "Name": "Bolt", "StencilValue": 2},
                            {"NodeId": 0, "Name": "BackNut", "StencilValue": 3},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            report = inspect_single_pair(
                "SyntheticCase", cad_p, mask_p, json_p, real_p, out_p, InspectionConfig()
            )
            self.assertTrue((out_p / "inspection_report.json").is_file())
            self.assertTrue((out_p / "annotated_cad.png").is_file())
            self.assertTrue((out_p / "annotated_real.png").is_file())
            self.assertTrue((out_p / "registration_overlay.png").is_file())
            self.assertEqual(report["status_counts"].get("OCCLUDED_IN_CAD_VIEW"), 1)


if __name__ == "__main__":
    unittest.main()
