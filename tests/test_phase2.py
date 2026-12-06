"""Regression tests for Phase 2 fastener verification and evaluation metrics."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.dataset_loader import ComponentSpec
from src.evaluation import compute_classification_metrics
from src.fastener_verifier import FastenerConfig, verify_components_phase2
from src.roi_extractor import extract_component_rois


def _make_synthetic_scene(
    bolt_present: bool,
    empty_hole: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic CAD, real, and stencil arrays for fastener unit tests."""
    cad = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.rectangle(cad, (20, 20), (280, 280), (160, 100, 40), -1)
    # Draw hex bolt + washer on CAD
    cv2.circle(cad, (150, 150), 50, (180, 180, 60), -1)
    cv2.circle(cad, (150, 150), 35, (40, 200, 220), -1)
    cv2.line(cad, (135, 140), (165, 160), (20, 60, 80), 2)

    real = np.full((300, 300, 3), 135, dtype=np.uint8)
    cv2.rectangle(real, (20, 20), (280, 280), (120, 120, 120), -1)

    if bolt_present:
        # Outer washer ring + raised hex head with internal facets/markings
        cv2.circle(real, (150, 150), 50, (150, 150, 150), 2)
        pts = np.array(
            [[150, 115], [180, 132], [180, 168], [150, 185], [120, 168], [120, 132]],
            dtype=np.int32,
        )
        cv2.fillPoly(real, [pts], (175, 175, 175))
        cv2.polylines(real, [pts], True, (60, 60, 60), 2)
        cv2.line(real, (135, 140), (165, 160), (70, 70, 70), 2)
        cv2.line(real, (165, 140), (135, 160), (220, 220, 220), 2)
    elif empty_hole:
        # Smooth circular hole rim with uniform flat interior (no internal edges)
        cv2.circle(real, (150, 150), 35, (108, 108, 108), -1)
        cv2.circle(real, (150, 150), 35, (70, 70, 70), 2)

    stencil = np.zeros((300, 300), dtype=np.uint8)
    stencil[20:280, 20:280] = 1
    cv2.circle(stencil, (150, 150), 50, 2, -1)  # Washer
    cv2.circle(stencil, (150, 150), 35, 3, -1)  # Bolt/Nut
    return cad, real, stencil


class TestPhase2FastenerVerifier(unittest.TestCase):
    """Regression tests for Phase 2 component-specific verification."""

    def test_empty_circular_hole_classified_absent(self) -> None:
        cad, real, stencil = _make_synthetic_scene(bolt_present=False, empty_hole=True)
        comps = (ComponentSpec(node_id=0, name="Bolts_M8_1", stencil_value=3),)
        rois = extract_component_rois(
            stencil, comps, np.eye(3), (300, 300), registration_success=True
        )
        results = verify_components_phase2(cad, real, rois, registration_success=True, registration_grad_ncc=0.6)
        self.assertEqual(results[0].status, "ABSENT")
        self.assertIsNotNone(results[0].evidence)
        self.assertTrue(results[0].evidence.empty_hole_likely)

    def test_installed_bolt_and_nut_and_washer(self) -> None:
        cad, real, stencil = _make_synthetic_scene(bolt_present=True, empty_hole=False)
        comps = (
            ComponentSpec(node_id=0, name="Large_washer_1", stencil_value=2),
            ComponentSpec(node_id=0, name="Bolts_M8_3", stencil_value=3),
            ComponentSpec(node_id=0, name="hex nut style 1", stencil_value=3),
        )
        rois = extract_component_rois(
            stencil, comps, np.eye(3), (300, 300), registration_success=True
        )
        results = verify_components_phase2(cad, real, rois, registration_success=True, registration_grad_ncc=0.6)
        self.assertEqual(results[0].category, "WASHER")
        self.assertEqual(results[1].category, "BOLT")
        self.assertEqual(results[1].status, "PRESENT")
        self.assertEqual(results[2].category, "NUT")
        self.assertEqual(results[2].status, "PRESENT")

    def test_low_resolution_occluded_and_poor_registration(self) -> None:
        cad, real, stencil = _make_synthetic_scene(bolt_present=True, empty_hole=False)
        stencil[10:15, 10:15] = 4  # 25 px -> LOW_VISIBILITY
        comps = (
            ComponentSpec(node_id=0, name="Bolts_M8_1", stencil_value=3),
            ComponentSpec(node_id=0, name="Small_Washer_1", stencil_value=4),
            ComponentSpec(node_id=0, name="Hidden_Nut", stencil_value=5),
        )
        # Poor registration -> inspectable bolt must be UNCERTAIN, never ABSENT
        rois_bad = extract_component_rois(
            stencil, comps, np.eye(3), (300, 300), registration_success=False
        )
        res_bad = verify_components_phase2(cad, real, rois_bad, registration_success=False)
        self.assertEqual(res_bad[0].status, "UNCERTAIN")
        self.assertEqual(res_bad[1].status, "LOW_VISIBILITY")
        self.assertEqual(res_bad[2].status, "OCCLUDED_IN_CAD_VIEW")

    def test_uncertain_band_classification(self) -> None:
        cad, real, stencil = _make_synthetic_scene(bolt_present=True, empty_hole=False)
        comps = (ComponentSpec(node_id=0, name="Bolts_M8_1", stencil_value=3),)
        rois = extract_component_rois(
            stencil, comps, np.eye(3), (300, 300), registration_success=True
        )
        # Force a wide threshold band so valid component lands in UNCERTAIN
        cfg = FastenerConfig(present_threshold=0.99, absent_threshold=0.05)
        results = verify_components_phase2(
            cad, real, rois, registration_success=True, registration_grad_ncc=0.6, config=cfg
        )
        self.assertEqual(results[0].status, "UNCERTAIN")

    def test_evaluation_metrics_calculation(self) -> None:
        pairs = [
            ("PRESENT", "PRESENT"),
            ("PRESENT", "PRESENT"),
            ("ABSENT", "ABSENT"),
            ("PRESENT", "ABSENT"),
            ("ABSENT", "UNCERTAIN"),
        ]
        m = compute_classification_metrics(pairs)
        self.assertEqual(m["evaluable_gt_count"], 5)
        self.assertEqual(m["decided_count"], 4)
        self.assertEqual(m["uncertain_or_other_count"], 1)
        self.assertEqual(m["confusion_matrix"], {"tp": 2, "fp": 0, "tn": 1, "fn": 1})
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 0.6667, places=3)


if __name__ == "__main__":
    unittest.main()
