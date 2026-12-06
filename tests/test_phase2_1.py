"""Regression tests for Phase 2.1 dedicated annular washer verification."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.registration import compute_gradient_map
from src.washer_verifier import WasherConfig, verify_washer_component


def _make_washer_scene(
    washer_present: bool,
    contrast_delta: int = 45,
    partial_arc: bool = False,
    shift_real_xy: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic CAD/real washer scene for unit testing."""
    cad = np.full((260, 260), 80, dtype=np.uint8)
    cv2.circle(cad, (130, 130), 50, 170, -1)
    cv2.circle(cad, (130, 130), 30, 50, -1)

    mask = np.zeros((260, 260), dtype=np.uint8)
    cv2.circle(mask, (130, 130), 50, 255, -1)
    cv2.circle(mask, (130, 130), 30, 0, -1)
    if partial_arc:
        mask[130:, :] = 0  # Keep only top half crescent

    real_gray = np.full((260, 260), 120, dtype=np.uint8)
    cx = 130 + shift_real_xy[0]
    cy = 130 + shift_real_xy[1]
    if washer_present:
        cv2.circle(real_gray, (cx, cy), 50, 120 + contrast_delta, -1)
        cv2.circle(real_gray, (cx, cy), 50, max(0, 120 - contrast_delta), 2)
        cv2.circle(real_gray, (cx, cy), 30, 120, -1)

    cad_grad = compute_gradient_map(cad, blur_sigma=0.8)
    real_grad = compute_gradient_map(real_gray, blur_sigma=0.8)
    real_edges = cv2.Canny(real_gray, 45, 135)
    real_edges_dil = cv2.dilate(
        real_edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    return cad_grad, real_grad, real_gray, real_edges, real_edges_dil, mask


class TestPhase21WasherVerifier(unittest.TestCase):
    """Unit tests for annular washer verification edge cases."""

    def test_visible_washer_present(self) -> None:
        cg, rg, rgray, re, red, mask = _make_washer_scene(washer_present=True, contrast_delta=50)
        status, score, _, _, ev, _ = verify_washer_component(
            cg, rg, rgray, re, red, mask, registration_grad_ncc=0.6
        )
        self.assertEqual(status, "PRESENT")
        self.assertIsNotNone(score)
        self.assertGreaterEqual(score, 0.50)
        self.assertIsNotNone(ev)
        self.assertGreater(ev.outer_edge_continuity, 0.5)

    def test_missing_washer_absent(self) -> None:
        cg, rg, rgray, re, red, mask = _make_washer_scene(washer_present=False)
        status, score, _, _, _, _ = verify_washer_component(
            cg, rg, rgray, re, red, mask, registration_grad_ncc=0.6
        )
        self.assertEqual(status, "ABSENT")
        self.assertIsNotNone(score)
        self.assertLessEqual(score, 0.32)

    def test_low_contrast_washer_not_forced_present(self) -> None:
        cg, rg, rgray, re, red, mask = _make_washer_scene(washer_present=True, contrast_delta=5)
        status, _, _, _, _, _ = verify_washer_component(
            cg, rg, rgray, re, red, mask, registration_grad_ncc=0.6
        )
        self.assertIn(status, ("UNCERTAIN", "ABSENT"))

    def test_partially_occluded_washer_crescent(self) -> None:
        cg, rg, rgray, re, red, mask = _make_washer_scene(
            washer_present=True, contrast_delta=50, partial_arc=True
        )
        status, score, _, _, _, _ = verify_washer_component(
            cg, rg, rgray, re, red, mask, registration_grad_ncc=0.6
        )
        self.assertEqual(status, "PRESENT")
        self.assertIsNotNone(score)

    def test_incorrect_local_alignment_beyond_search_window(self) -> None:
        cg, rg, rgray, re, red, mask = _make_washer_scene(
            washer_present=True, contrast_delta=50, shift_real_xy=(35, 35)
        )
        cfg = WasherConfig(max_local_shift_px=6)
        status, _, _, _, _, _ = verify_washer_component(
            cg, rg, rgray, re, red, mask, registration_grad_ncc=0.6, config=cfg
        )
        self.assertNotEqual(status, "PRESENT")

    def test_ambiguous_annular_structure_returns_uncertain(self) -> None:
        cg, rg, rgray, re, red, mask = _make_washer_scene(
            washer_present=True, contrast_delta=12, partial_arc=True
        )
        cfg = WasherConfig(present_threshold=0.90, absent_threshold=0.10)
        status, _, _, _, _, _ = verify_washer_component(
            cg, rg, rgray, re, red, mask, registration_grad_ncc=0.6, config=cfg
        )
        self.assertEqual(status, "UNCERTAIN")


if __name__ == "__main__":
    unittest.main()
