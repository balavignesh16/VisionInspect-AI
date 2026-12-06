"""Phase 3 tests for the VisionInspect AI Streamlit application."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.app.components import (
    list_available_samples,
    run_inspection_bundle,
    validate_custom_upload,
)
from src.app.report_generator import (
    build_inspection_report_payload,
    encode_bgr_to_png_bytes,
    report_to_csv_bytes,
    report_to_json_bytes,
)


class TestPhase3Dashboard(unittest.TestCase):
    """Tests for Streamlit app imports, dataset selection, pipeline, exports, and upload validation."""

    def test_application_imports(self) -> None:
        import app  # noqa: F401
        from src.app import components, dashboard, report_generator  # noqa: F401

        self.assertTrue(callable(dashboard.render_dashboard))

    def test_streamlit_apptest_startup(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=45)
        at.run()
        self.assertFalse(at.exception)

    def test_dataset_selection_all_five_samples(self) -> None:
        root = Path("data/raw/AI_sample_CAD")
        if not root.exists():
            self.skipTest("data/raw/AI_sample_CAD not present")
        grouped = list_available_samples(root)
        self.assertIn("TestCase1", grouped)
        self.assertIn("TestCase2", grouped)
        self.assertEqual(len(grouped["TestCase1"]), 4)
        self.assertEqual(len(grouped["TestCase2"]), 1)

    def test_inspection_pipeline_integration_and_report_downloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            cad = np.zeros((200, 200, 4), dtype=np.uint8)
            cad[:, :, 3] = 255
            cv2.rectangle(cad, (30, 30), (170, 170), (180, 90, 40, 255), -1)
            real = np.full((200, 200, 4), (140, 140, 140, 255), dtype=np.uint8)
            cv2.rectangle(real, (32, 31), (172, 171), (105, 105, 105, 255), -1)

            mask = np.zeros((200, 200, 3), dtype=np.uint8)
            mask[30:170, 30:170, 2] = 1

            cad_p = tmp / "FG_00.png"
            real_p = tmp / "BG_00.png"
            mask_p = tmp / "Mask_00_00.bmp"
            json_p = tmp / "0000.json"
            out_p = tmp / "out"

            cv2.imwrite(str(cad_p), cad)
            cv2.imwrite(str(real_p), real)
            cv2.imwrite(str(mask_p), mask)
            json_p.write_text(
                json.dumps({"Mask_00_00.bmp": [{"NodeId": 0, "Name": "Box", "StencilValue": 1}]}),
                encoding="utf-8",
            )

            bundle = run_inspection_bundle("TestCase", cad_p, mask_p, json_p, real_p, out_p)
            payload = bundle.report_payload
            self.assertEqual(payload["total_mapped_components"], 1)

            json_bytes = report_to_json_bytes(payload)
            parsed = json.loads(json_bytes.decode("utf-8"))
            self.assertEqual(parsed["sample_name"], "BG_00.png")
            self.assertIn("limitations", parsed)

            csv_bytes = report_to_csv_bytes(payload)
            rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
            self.assertEqual(len(rows), 2)  # header + 1 component

            png_bytes = encode_bgr_to_png_bytes(bundle.annotated_real_full_bgr)
            self.assertTrue(png_bytes.startswith(b"\x89PNG"))

    def test_invalid_upload_validation(self) -> None:
        # Missing files
        ok, errs, _ = validate_custom_upload(None, None, None, None)
        self.assertFalse(ok)
        self.assertEqual(len(errs), 4)

        # Dimension mismatch + invalid JSON
        ok_img = cv2.imencode(".png", np.zeros((50, 50, 3), dtype=np.uint8))[1].tobytes()
        other_img = cv2.imencode(".png", np.zeros((60, 60, 3), dtype=np.uint8))[1].tobytes()
        ok2, errs2, _ = validate_custom_upload(ok_img, ok_img, other_img, b"{not json")
        self.assertFalse(ok2)
        self.assertTrue(any("dimensions" in e for e in errs2))
        self.assertTrue(any("Invalid JSON" in e for e in errs2))

    def test_report_payload_builder(self) -> None:
        payload = build_inspection_report_payload(
            sample_name="BG_00.png",
            case_name="TestCase1",
            registration_metrics={"success": True, "gradient_ncc": 0.55},
            components=[{"stencil_value": 1, "name": "Box", "category": "PLATE", "pixel_area": 1000, "status": "PRESENT", "heuristic_score": 0.7, "evidence_quality": 0.9, "reason": "ok"}],
            config={"min_visible_area_px": 150},
        )
        self.assertEqual(payload["status_counts"]["PRESENT"], 1)
        self.assertIn("timestamp_utc", payload)


if __name__ == "__main__":
    unittest.main()
