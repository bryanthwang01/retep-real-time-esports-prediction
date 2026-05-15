from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def preprocess_scoreboard_crop(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    return thr


def _load_rois(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _scale_roi(
    roi: dict[str, int], img_shape: tuple[int, int, int], ref_w: int, ref_h: int
) -> tuple[int, int, int, int]:
    h, w = img_shape[:2]
    sx = w / float(ref_w)
    sy = h / float(ref_h)
    x = int(round(roi["x"] * sx))
    y = int(round(roi["y"] * sy))
    rw = max(1, int(round(roi["w"] * sx)))
    rh = max(1, int(round(roi["h"] * sy)))
    x2 = min(w, x + rw)
    y2 = min(h, y + rh)
    x = max(0, x)
    y = max(0, y)
    return x, y, x2 - x, y2 - y


def _ocr_text(crop_bgr: np.ndarray, *, mode: str) -> str:
    try:
        import pytesseract
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Install pytesseract (`pip install pytesseract`) and the system Tesseract binary "
            "(macOS: `brew install tesseract`)."
        ) from e

    proc = preprocess_scoreboard_crop(crop_bgr)
    # Upscale small crops for more stable digit reads
    proc = cv2.resize(proc, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    if mode == "digits":
        whitelist = "0123456789"
        cfg = f"--oem 3 --psm 7 -c tessedit_char_whitelist={whitelist}"
    elif mode == "clock":
        whitelist = "0123456789:"
        cfg = f"--oem 3 --psm 7 -c tessedit_char_whitelist={whitelist}"
    else:
        cfg = "--oem 3 --psm 7"
    txt = pytesseract.image_to_string(proc, config=cfg)
    return (txt or "").strip()


def extract_scoreboard_fields(image_path: Path, rois_yaml: Path) -> dict[str, str]:
    """
    ROI-driven OCR. Define `reference_size` and per-field ROIs in YAML (see configs/hud_rois.example.yaml).

    Returns string fields (empty string if OCR returns nothing).
    """
    cfg = _load_rois(rois_yaml)
    ref = cfg.get("reference_size") or [1920, 1080]
    ref_w, ref_h = int(ref[0]), int(ref[1])
    fields_cfg: dict[str, Any] = dict(cfg.get("fields") or {})

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    out: dict[str, str] = {}
    for name, spec in fields_cfg.items():
        roi = {
            "x": int(spec["x"]),
            "y": int(spec["y"]),
            "w": int(spec["w"]),
            "h": int(spec["h"]),
        }
        mode = str(spec.get("mode", "digits"))
        x, y, rw, rh = _scale_roi(roi, img.shape, ref_w, ref_h)
        crop = img[y : y + rh, x : x + rw]
        if crop.size == 0:
            out[name] = ""
            continue
        raw = _ocr_text(crop, mode=mode)
        if mode == "digits":
            m = re.search(r"-?\d+", raw)
            out[name] = m.group(0) if m else ""
        elif mode == "clock":
            m = re.search(r"\d{1,2}:\d{2}", raw)
            out[name] = m.group(0) if m else raw
        else:
            out[name] = raw

    out["notes"] = f"OCR using ROIs from {rois_yaml.name}; tune ROIs for your broadcast layout."
    return out


def extract_scoreboard_stub(image_path: Path) -> dict[str, str]:
    """Backward-compatible stub when no ROI YAML is provided."""
    p = Path(image_path)
    img = cv2.imread(str(p))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {p}")
    _ = preprocess_scoreboard_crop(img)
    return {
        "blue_kills": "",
        "red_kills": "",
        "blue_towers": "",
        "red_towers": "",
        "game_time_sec": "",
        "notes": "No ROI YAML passed. Use extract_scoreboard_fields(image, rois_yaml) or scripts/run_hud_ocr.py.",
    }
