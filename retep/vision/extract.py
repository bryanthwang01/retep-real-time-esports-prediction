from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import cv2
import numpy as np

from retep.vision.backends import OCRBackend, OCRResult, create_backend
from retep.vision.parsers import (
    parse_field,
    parse_game_clock,
    parse_gold,
    parse_int_count,
    parse_kill_score,
    parse_single_int,
)
from retep.vision.preprocess import crop_region, preprocess_for_ocr, save_debug_crop
from retep.vision.regions import Region, load_region_config, region_to_box


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class ExtractionOptions:
    backend_name: str = "tesseract"
    save_debug_crops: Path | None = None


def iter_images(input_dir: Path) -> Iterable[Path]:
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def extract_folder(
    input_dir: Path,
    regions_path: Path,
    *,
    backend_name: str = "tesseract",
    save_debug_crops: Path | None = None,
) -> list[dict[str, object]]:
    regions = load_region_config(regions_path)
    backend = create_backend(backend_name)
    return [
        extract_image(path, regions, backend=backend, save_debug_crops=save_debug_crops)
        for path in iter_images(input_dir)
    ]


def extract_image(
    image_path: Path,
    regions: dict[str, Region],
    *,
    backend: OCRBackend,
    save_debug_crops: Path | None = None,
) -> dict[str, object]:
    record = _base_record(image_path)
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        height, width = image.shape[:2]
        has_separate_kill_regions = _has_separate_kill_regions(regions)
        for name, region in regions.items():
            box = region_to_box(region, width, height)
            crop = crop_region(image, box)
            proc = preprocess_for_ocr(crop, region.preset)
            if save_debug_crops is not None:
                debug_stem = _safe_debug_stem(image_path)
                save_debug_crop(save_debug_crops / debug_stem / f"{name}_raw.png", crop)
                save_debug_crop(save_debug_crops / debug_stem / f"{name}_proc.png", proc)

            if (region.preset or "").lower() == "icons":
                _apply_icon_region(record, name, proc)
                continue

            result = _read_region_text(backend, proc, name, region)
            _record_raw_region(record, name, result.text, result.confidence)
            if name.lower() in {"score_kills", "kills", "kill_score"} and has_separate_kill_regions:
                continue
            _apply_parsed_region(record, name, result.text, result.confidence)

        missing = _missing_core_fields(record)
        record["parse_status"] = "ok" if not missing else "partial"
        record["error"] = ""
        if missing:
            record["error"] = "missing_fields=" + ",".join(missing)
    except Exception as e:
        record["parse_status"] = "error"
        record["error"] = str(e)
    return record


def _base_record(image_path: Path) -> dict[str, object]:
    return {
        "image_path": str(image_path),
        "match_id": infer_match_id(image_path),
        "frame_time_seconds": infer_frame_time_seconds(image_path),
        "game_clock_seconds": None,
        "blue_team_kills": None,
        "red_team_kills": None,
        "blue_gold": None,
        "red_gold": None,
        "blue_towers": None,
        "red_towers": None,
        "blue_dragons": None,
        "red_dragons": None,
        "blue_grubs": None,
        "red_grubs": None,
        "game_clock_confidence": None,
        "blue_team_kills_confidence": None,
        "red_team_kills_confidence": None,
        "blue_team_kills_raw_text": "",
        "red_team_kills_raw_text": "",
        "blue_gold_confidence": None,
        "red_gold_confidence": None,
        "blue_towers_confidence": None,
        "red_towers_confidence": None,
        "blue_dragons_confidence": None,
        "red_dragons_confidence": None,
        "blue_grubs_confidence": None,
        "red_grubs_confidence": None,
        "blue_grubs_raw_text": "",
        "red_grubs_raw_text": "",
        "blue_dragons_method": "",
        "red_dragons_method": "",
        "blue_dragons_debug_value": "",
        "red_dragons_debug_value": "",
        "parse_status": "pending",
        "error": "",
    }


def _apply_parsed_region(
    record: dict[str, object],
    region_name: str,
    raw_text: str,
    confidence: float | None,
) -> None:
    parsed = parse_field(region_name, raw_text)
    name = region_name.lower()

    if name in {"game_clock", "game_time", "clock", "timer"}:
        record["game_clock_seconds"] = parsed if isinstance(parsed, int) else parse_game_clock(raw_text)
        record["game_clock_confidence"] = confidence
    elif name in {"score_kills", "kills", "kill_score"}:
        score = parsed if isinstance(parsed, tuple) else parse_kill_score(raw_text)
        if score is not None:
            record["blue_team_kills"], record["red_team_kills"] = score
            record["blue_team_kills_confidence"] = confidence
            record["red_team_kills_confidence"] = confidence
    elif name in {"blue_team_kills", "blue_kills"}:
        record["blue_team_kills"] = parsed if isinstance(parsed, int) else parse_single_int(raw_text)
        record["blue_team_kills_confidence"] = confidence
    elif name in {"red_team_kills", "red_kills"}:
        record["red_team_kills"] = parsed if isinstance(parsed, int) else parse_single_int(raw_text)
        record["red_team_kills_confidence"] = confidence
    elif name == "gold":
        golds = _parse_pair(raw_text, parser=parse_gold)
        if golds:
            record["blue_gold"], record["red_gold"] = golds
            record["blue_gold_confidence"] = confidence
            record["red_gold_confidence"] = confidence
    elif name == "blue_gold":
        record["blue_gold"] = parsed if isinstance(parsed, int) else parse_gold(raw_text)
        record["blue_gold_confidence"] = confidence
    elif name == "red_gold":
        record["red_gold"] = parsed if isinstance(parsed, int) else parse_gold(raw_text)
        record["red_gold_confidence"] = confidence
    elif name in {"blue_towers", "blue_tower"}:
        record["blue_towers"] = parsed if isinstance(parsed, int) else parse_int_count(raw_text, max_value=11)
        record["blue_towers_confidence"] = confidence
    elif name in {"red_towers", "red_tower"}:
        record["red_towers"] = parsed if isinstance(parsed, int) else parse_int_count(raw_text, max_value=11)
        record["red_towers_confidence"] = confidence
    elif name in {"blue_dragons", "blue_objectives"}:
        record["blue_dragons"] = parsed if isinstance(parsed, int) else parse_int_count(raw_text, max_value=10)
        record["blue_dragons_confidence"] = confidence
    elif name in {"red_dragons", "red_objectives"}:
        record["red_dragons"] = parsed if isinstance(parsed, int) else parse_int_count(raw_text, max_value=10)
        record["red_dragons_confidence"] = confidence
    elif name == "blue_grubs":
        record["blue_grubs"] = parsed if isinstance(parsed, int) else parse_single_int(raw_text, max_value=6)
        record["blue_grubs_confidence"] = confidence
    elif name == "red_grubs":
        record["red_grubs"] = parsed if isinstance(parsed, int) else parse_single_int(raw_text, max_value=6)
        record["red_grubs_confidence"] = confidence


def infer_match_id(image_path: Path) -> str | None:
    text = " ".join(image_path.parts)
    match = re.search(r"\b(?:NA1|EUW1|EUN1|KR|BR1|LA1|LA2|OC1|TR1|RU|JP1)_?\d{6,}\b", text, re.I)
    if match:
        return match.group(0)
    match = re.search(r"\bmatch[-_]?([A-Za-z0-9][A-Za-z0-9_-]{4,})\b", image_path.stem, re.I)
    return match.group(1) if match else None


def infer_frame_time_seconds(image_path: Path) -> int | None:
    stem = image_path.stem
    match = re.search(r"\b(\d{1,2})m(\d{1,2})s\b", stem, re.I)
    if match:
        return int(match.group(1)) * 60 + int(match.group(2))
    match = re.search(r"\b(?:t|time|sec|seconds)[-_]?(\d{1,5})\b", stem, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(\d{1,2})[-_](\d{2})[-_](\d{2})\b", stem)
    if match:
        return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3))
    return None


def _parse_pair(text: str, *, parser) -> tuple[int, int] | None:
    parts = re.split(r"[-/| ]+", text)
    values: list[int] = []
    for part in parts:
        value = parser(part)
        if value is not None:
            values.append(value)
    if len(values) >= 2:
        return values[0], values[1]
    return None


def _missing_core_fields(record: dict[str, object]) -> list[str]:
    return [
        field
        for field in ("game_clock_seconds", "blue_team_kills", "red_team_kills")
        if record.get(field) is None
    ]


def _read_region_text(
    backend: OCRBackend,
    proc,
    region_name: str,
    region: Region,
) -> OCRResult:
    max_value = _single_int_max_for_region(region_name, region)
    if max_value is None:
        return backend.read_text(proc, whitelist=region.whitelist, psm=region.psm)

    attempts: list[OCRResult] = []
    for psm in _digit_psm_order(region.psm):
        result = backend.read_text(proc, whitelist="0123456789", psm=psm)
        attempts.append(result)
        if parse_single_int(result.text, max_value=max_value) is not None:
            return result
    for result in attempts:
        if result.text.strip():
            return result
    return attempts[0] if attempts else OCRResult(text="", confidence=None)


def _single_int_max_for_region(region_name: str, region: Region) -> int | None:
    name = region_name.lower()
    if (region.preset or "").lower() != "digits":
        return None
    if name in {"score_kills", "kills", "kill_score"}:
        return None
    if "kill" in name:
        return 80
    if "tower" in name:
        return 11
    if "grub" in name:
        return 6
    if "dragon" in name or "objective" in name:
        return 10
    return None


def _digit_psm_order(configured_psm: int) -> list[int]:
    order: list[int] = []
    for psm in (configured_psm, 10, 8, 7):
        if psm not in order:
            order.append(psm)
    return order


def _has_separate_kill_regions(regions: dict[str, Region]) -> bool:
    names = {name.lower() for name in regions}
    blue_names = {"blue_team_kills", "blue_kills"}
    red_names = {"red_team_kills", "red_kills"}
    return bool(names & blue_names) and bool(names & red_names)


def _record_raw_region(
    record: dict[str, object],
    region_name: str,
    raw_text: str,
    confidence: float | None,
) -> None:
    record[f"raw_{region_name}"] = raw_text
    record[f"confidence_{region_name}"] = confidence
    record[f"{region_name}_raw_text"] = raw_text


def _apply_icon_region(record: dict[str, object], region_name: str, proc) -> None:
    count, confidence, debug = _estimate_icon_count(proc)
    name = region_name.lower()
    side = "blue" if name.startswith("blue_") else "red" if name.startswith("red_") else None
    if side is None or "dragon" not in name:
        return
    record[f"{side}_dragons"] = count
    record[f"{side}_dragons_confidence"] = confidence
    record[f"{side}_dragons_method"] = "experimental_blob_count"
    record[f"{side}_dragons_debug_value"] = debug
    record[f"{side}_dragons_raw_text"] = debug


def _estimate_icon_count(proc) -> tuple[int | None, float | None, str]:
    if proc is None or getattr(proc, "size", 0) == 0:
        return None, None, "empty_crop"
    gray = proc if len(proc.shape) == 2 else cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(mask) > mask.size / 2:
        mask = cv2.bitwise_not(mask)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area >= 20 and width >= 3 and height >= 3:
            areas.append(area)
    count = len(areas)
    if 0 <= count <= 4:
        confidence = min(1.0, count / 4.0 + 0.25) if count else 0.25
        return count, confidence, f"blob_count={count};areas={areas}"
    return None, 0.0, f"uncertain_blob_count={count};areas={areas}"


def _safe_debug_stem(image_path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", image_path.stem)
