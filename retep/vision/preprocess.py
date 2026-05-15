from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def crop_region(image_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return image_bgr[y1:y2, x1:x2].copy()


def preprocess_for_ocr(crop_bgr: np.ndarray, preset: str = "default") -> np.ndarray:
    """
    Region-specific preprocessing for small HUD text.

    Presets are intentionally simple and tunable from config:
    - clock: high contrast thresholding for white timer text.
    - digits: similar treatment for small scoreboard numbers.
    - gold: lighter thresholding to preserve decimal points and K/k.
    - default: contrast-enhanced grayscale.
    """
    if crop_bgr.size == 0:
        return crop_bgr

    preset = (preset or "default").lower()
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = _upscale(gray, factor=3.0 if preset in {"clock", "digits", "gold"} else 2.0)
    gray = _contrast(gray)

    if preset in {"clock", "digits"}:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
        )
    if preset == "gold":
        gray = cv2.bilateralFilter(gray, 5, 35, 35)
        _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return _sharpen(thr)
    if preset == "threshold":
        _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thr
    if preset == "adaptive":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
        )
    if preset == "sharp":
        return _sharpen(gray)
    return gray


def save_debug_crop(path: Path, crop: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), crop)


def _upscale(gray: np.ndarray, factor: float) -> np.ndarray:
    return cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def _contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _sharpen(gray: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(gray, -1, kernel)
