from __future__ import annotations

from pathlib import Path

from retep.vision.backends import create_backend
from retep.vision.extract import extract_image
from retep.vision.preprocess import preprocess_for_ocr
from retep.vision.regions import load_region_config


def preprocess_scoreboard_crop(bgr):
    """Backward-compatible preprocessing helper used by early OCR experiments."""
    return preprocess_for_ocr(bgr, preset="digits")


def extract_scoreboard_fields(image_path: Path, rois_yaml: Path) -> dict[str, object]:
    """
    Backward-compatible single-image entry point.

    `rois_yaml` may be the old YAML ROI file or the newer normalized JSON config.
    For batch use, prefer scripts/run_ocr.py.
    """
    regions = load_region_config(rois_yaml)
    backend = create_backend("tesseract")
    return extract_image(Path(image_path), regions, backend=backend)


def extract_scoreboard_stub(image_path: Path) -> dict[str, str]:
    """Backward-compatible stub when no ROI config is provided."""
    return {
        "image_path": str(image_path),
        "blue_team_kills": "",
        "red_team_kills": "",
        "blue_towers": "",
        "red_towers": "",
        "game_clock_seconds": "",
        "notes": "No ROI config passed. Use scripts/run_ocr.py with configs/ocr_regions_default.json.",
    }
