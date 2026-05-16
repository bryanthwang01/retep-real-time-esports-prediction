from __future__ import annotations

from pathlib import Path

from retep.vision.backends import create_backend
from retep.vision.extract import extract_image
from retep.vision.preprocess import preprocess_for_ocr
from retep.vision.regions import load_region_config


def preprocess_scoreboard_crop(bgr):
    """Digit-oriented preprocessing for HUD crops (delegates to preprocess_for_ocr)."""
    return preprocess_for_ocr(bgr, preset="digits")


def extract_scoreboard_fields(image_path: Path, rois_yaml: Path) -> dict[str, object]:
    """Run OCR on one image using a YAML or JSON ROI config (see configs/)."""
    regions = load_region_config(rois_yaml)
    backend = create_backend("tesseract")
    return extract_image(Path(image_path), regions, backend=backend)
