"""Dataset discovery and JSON/image loading utilities for VisionInspect AI."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComponentSpec:
    """Single component entry parsed from a dataset JSON mapping."""

    node_id: int
    name: str
    stencil_value: int


@dataclass(frozen=True)
class TestCasePaths:
    """Resolved file paths for a single CAD-to-real test case."""

    case_name: str
    root_dir: Path
    json_path: Path
    cad_path: Path
    mask_path: Path
    real_image_paths: tuple[Path, ...]


@dataclass(frozen=True)
class ParsedMapping:
    """Parsed JSON mapping with discrepancy metadata."""

    json_mask_key: str
    resolved_mask_filename: str
    mask_key_matches_filename: bool
    components: tuple[ComponentSpec, ...]


def discover_test_cases(dataset_root: Path) -> list[TestCasePaths]:
    """Discover test cases under the extracted dataset directory.

    A directory is treated as a test case if it contains `0000.json`.
    Results are sorted deterministically with the root case first.
    """
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    json_files = sorted(dataset_root.rglob("0000.json"))
    if not json_files:
        raise FileNotFoundError(f"No 0000.json files found under {dataset_root}")

    cases: list[TestCasePaths] = []
    for json_path in json_files:
        case_dir = json_path.parent
        case_name = "TestCase1" if case_dir == dataset_root else case_dir.name

        cad_path = case_dir / "FG_00.png"
        mask_path = case_dir / "Mask_00_00.bmp"
        if not cad_path.is_file():
            raise FileNotFoundError(f"Missing CAD reference image: {cad_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing segmentation mask: {mask_path}")

        real_images = tuple(sorted(case_dir.glob("BG_00*.png")))
        if not real_images:
            raise FileNotFoundError(f"No BG_00*.png real images found in {case_dir}")

        cases.append(
            TestCasePaths(
                case_name=case_name,
                root_dir=case_dir,
                json_path=json_path,
                cad_path=cad_path,
                mask_path=mask_path,
                real_image_paths=real_images,
            )
        )

    cases.sort(key=lambda c: (0 if c.case_name == "TestCase1" else 1, c.case_name))
    logger.info("Discovered %d test case(s) under %s", len(cases), dataset_root)
    return cases


def parse_component_mapping(json_path: Path, actual_mask_path: Path) -> ParsedMapping:
    """Parse component mapping JSON, handling mismatched mask key names."""
    with json_path.open("r", encoding="utf-8") as handle:
        raw_data: dict[str, Any] = json.load(handle)

    if not isinstance(raw_data, dict) or not raw_data:
        raise ValueError(f"Expected non-empty JSON object in {json_path}")

    actual_name = actual_mask_path.name
    if actual_name in raw_data:
        mask_key = actual_name
        matches = True
    elif len(raw_data) == 1:
        mask_key = next(iter(raw_data.keys()))
        matches = False
        logger.warning(
            "JSON mask key '%s' in %s does not match actual mask filename '%s'; "
            "using fallback single-key resolution.",
            mask_key,
            json_path,
            actual_name,
        )
    else:
        raise KeyError(
            f"Mask key '{actual_name}' not found in {json_path}; keys={list(raw_data.keys())}"
        )

    entries = raw_data[mask_key]
    if not isinstance(entries, list):
        raise ValueError(f"Expected list under key '{mask_key}' in {json_path}")

    components: list[ComponentSpec] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid component entry at index {idx} in {json_path}")
        components.append(
            ComponentSpec(
                node_id=int(item["NodeId"]),
                name=str(item["Name"]),
                stencil_value=int(item["StencilValue"]),
            )
        )

    return ParsedMapping(
        json_mask_key=mask_key,
        resolved_mask_filename=actual_name,
        mask_key_matches_filename=matches,
        components=tuple(components),
    )


def load_image_pil(image_path: Path) -> Image.Image:
    """Load an image using Pillow without altering its original mode or channels."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    with Image.open(image_path) as img:
        img.load()
        return img.copy()


def load_image_cv2(image_path: Path) -> np.ndarray:
    """Load an image with OpenCV preserving bit depth and alpha/channel count."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    array = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if array is None:
        raise ValueError(f"OpenCV failed to decode image: {image_path}")
    return array
