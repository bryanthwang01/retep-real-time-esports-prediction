from __future__ import annotations

import re


def parse_game_clock(text: str | None) -> int | None:
    cleaned = _normalize_ocr_text(text)
    if not cleaned:
        return None

    cleaned = cleaned.replace(".", ":").replace(";", ":")
    cleaned = re.sub(r"\s+", "", cleaned)
    match = re.search(r"(\d{1,2}):(\d{1,2})", cleaned)
    if not match:
        return None
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    if seconds > 59:
        return None
    total = minutes * 60 + seconds
    if 0 <= total <= 5400:
        return total
    return None


def parse_kill_score(text: str | None) -> tuple[int, int] | None:
    if _has_unexpected_letters(text, allowed="oOiIlLsSbB"):
        return None
    cleaned = _normalize_ocr_text(text)
    if not cleaned:
        return None
    nums = [int(n) for n in re.findall(r"\d{1,2}", cleaned)]
    if len(nums) < 2:
        return None
    blue, red = nums[0], nums[1]
    if _valid_kills(blue) and _valid_kills(red):
        return blue, red
    return None


def parse_int_count(text: str | None, *, max_value: int = 80) -> int | None:
    if _has_unexpected_letters(text, allowed="oOiIlLsSbB"):
        return None
    cleaned = _normalize_ocr_text(text)
    if not cleaned:
        return None
    match = re.search(r"\d{1,3}", cleaned)
    if not match:
        return None
    value = int(match.group(0))
    if 0 <= value <= max_value:
        return value
    return None


def parse_gold(text: str | None) -> int | None:
    if _has_unexpected_letters(text, allowed="kKoOiIlLsSbB"):
        return None
    cleaned = _normalize_gold_text(text)
    if not cleaned:
        return None

    k_match = re.search(r"(\d{1,3}(?:\.\d{1,2})?)\s*k", cleaned)
    if k_match:
        value = int(round(float(k_match.group(1)) * 1000))
        return value if _valid_gold(value) else None

    number_text = re.sub(r"[^0-9]", "", cleaned)
    if not number_text:
        return None
    value = int(number_text)
    return value if _valid_gold(value) else None


def parse_field(region_name: str, text: str | None) -> int | tuple[int, int] | None:
    name = region_name.lower()
    if name in {"game_clock", "game_time", "clock", "timer"}:
        return parse_game_clock(text)
    if name in {"score_kills", "kills", "kill_score"}:
        return parse_kill_score(text)
    if "gold" in name:
        return parse_gold(text)
    if "tower" in name:
        return parse_int_count(text, max_value=11)
    if "dragon" in name or "objective" in name:
        return parse_int_count(text, max_value=10)
    if "kill" in name:
        return parse_int_count(text, max_value=80)
    return None


def _normalize_ocr_text(text: str | None) -> str:
    if text is None:
        return ""
    table = str.maketrans(
        {
            "O": "0",
            "o": "0",
            "I": "1",
            "l": "1",
            "|": "1",
            "S": "5",
            "s": "5",
            "B": "8",
        }
    )
    return str(text).translate(table).strip()


def _normalize_gold_text(text: str | None) -> str:
    cleaned = _normalize_ocr_text(text).lower()
    cleaned = cleaned.replace(",", "")
    cleaned = cleaned.replace(" ", "")
    return cleaned


def _valid_kills(value: int) -> bool:
    return 0 <= value <= 80


def _valid_gold(value: int) -> bool:
    return 0 <= value <= 200000


def _has_unexpected_letters(text: str | None, *, allowed: str) -> bool:
    if text is None:
        return False
    allowed_set = set(allowed)
    for ch in str(text):
        if ch.isalpha() and ch not in allowed_set:
            return True
    return False
