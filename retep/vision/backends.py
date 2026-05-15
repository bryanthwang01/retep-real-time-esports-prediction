from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class OCRResult:
    text: str
    confidence: float | None = None


class OCRBackend(Protocol):
    def read_text(
        self,
        image: np.ndarray,
        *,
        whitelist: str | None = None,
        psm: int = 7,
    ) -> OCRResult:
        ...


class TesseractBackend:
    def __init__(self) -> None:
        try:
            import pytesseract
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "pytesseract is not installed. Install Python dependencies with "
                "`pip install -r requirements.txt`, then install the system Tesseract binary."
            ) from e
        try:
            pytesseract.get_tesseract_version()
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "pytesseract is installed, but the Tesseract binary is not available. "
                "Install Tesseract and ensure the `tesseract` executable is on PATH."
            ) from e
        self._pytesseract = pytesseract

    def read_text(
        self,
        image: np.ndarray,
        *,
        whitelist: str | None = None,
        psm: int = 7,
    ) -> OCRResult:
        config = f"--oem 3 --psm {int(psm)}"
        if whitelist:
            config += f" -c tessedit_char_whitelist={whitelist}"

        data = self._pytesseract.image_to_data(
            image,
            config=config,
            output_type=self._pytesseract.Output.DICT,
        )
        words: list[str] = []
        confs: list[float] = []
        for text, conf in zip(data.get("text", []), data.get("conf", [])):
            text = (text or "").strip()
            if text:
                words.append(text)
            try:
                c = float(conf)
            except (TypeError, ValueError):
                continue
            if c >= 0:
                confs.append(c)
        confidence = float(sum(confs) / len(confs)) if confs else None
        return OCRResult(text=" ".join(words).strip(), confidence=confidence)


class EasyOCRBackend:
    def __init__(self) -> None:
        try:
            import easyocr
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "easyocr is not installed. Either install it separately or use `--backend tesseract`."
            ) from e
        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def read_text(
        self,
        image: np.ndarray,
        *,
        whitelist: str | None = None,
        psm: int = 7,
    ) -> OCRResult:
        allowlist = whitelist if whitelist else None
        results = self._reader.readtext(image, detail=1, paragraph=False, allowlist=allowlist)
        pieces: list[str] = []
        confs: list[float] = []
        for _, text, conf in results:
            if text:
                pieces.append(str(text).strip())
            try:
                confs.append(float(conf) * 100.0)
            except (TypeError, ValueError):
                pass
        confidence = float(sum(confs) / len(confs)) if confs else None
        return OCRResult(text=" ".join(pieces).strip(), confidence=confidence)


def create_backend(name: str) -> OCRBackend:
    key = name.lower().strip()
    if key == "tesseract":
        return TesseractBackend()
    if key == "easyocr":
        return EasyOCRBackend()
    raise ValueError(f"Unknown OCR backend {name!r}; expected `tesseract` or `easyocr`.")
