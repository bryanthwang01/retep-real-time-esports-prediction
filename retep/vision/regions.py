from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json

import yaml


@dataclass(frozen=True)
class Region:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    preset: str = "default"
    mode: str = "text"
    whitelist: str | None = None
    psm: int = 7


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def load_region_config(path: Path) -> dict[str, Region]:
    """
    Load normalized OCR regions.

    Preferred format is JSON:
      {"regions": {"game_clock": {"x1": 0.48, "y1": 0.04, "x2": 0.52, "y2": 0.07}}}

    For backward compatibility this also accepts the old YAML format with
    reference_size plus x/y/w/h fields.
    """
    raw = _load_raw_config(path)
    if "regions" in raw:
        return _parse_normalized_regions(raw["regions"])
    if "fields" in raw:
        return _parse_legacy_yaml_regions(raw)
    raise ValueError(f"No `regions` or `fields` section found in OCR config: {path}")


def _load_raw_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        if path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(f)
        else:
            data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"OCR config must be a mapping: {path}")
    return data


def _parse_normalized_regions(raw_regions: Any) -> dict[str, Region]:
    if not isinstance(raw_regions, dict):
        raise ValueError("`regions` must be a mapping from region name to coordinates")

    regions: dict[str, Region] = {}
    for name, spec in raw_regions.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Region {name!r} must be a mapping")
        mode = str(spec.get("mode", spec.get("type", "text")))
        preset = str(spec.get("preset", "default"))
        region = Region(
            name=str(name),
            x1=_clamp01(float(spec["x1"])),
            y1=_clamp01(float(spec["y1"])),
            x2=_clamp01(float(spec["x2"])),
            y2=_clamp01(float(spec["y2"])),
            preset=preset,
            mode=mode,
            whitelist=spec.get("whitelist") or _default_whitelist(name=str(name), mode=mode, preset=preset),
            psm=int(spec.get("psm", 7)),
        )
        if region.x2 <= region.x1 or region.y2 <= region.y1:
            raise ValueError(f"Region {name!r} has invalid bounds: {spec}")
        regions[region.name] = region
    return regions


def _parse_legacy_yaml_regions(raw: dict[str, Any]) -> dict[str, Region]:
    ref = raw.get("reference_size") or [1920, 1080]
    ref_w, ref_h = float(ref[0]), float(ref[1])
    out: dict[str, Region] = {}
    for name, spec in dict(raw.get("fields") or {}).items():
        x = float(spec["x"])
        y = float(spec["y"])
        w = float(spec["w"])
        h = float(spec["h"])
        mode = str(spec.get("mode", "text"))
        out[str(name)] = Region(
            name=str(name),
            x1=_clamp01(x / ref_w),
            y1=_clamp01(y / ref_h),
            x2=_clamp01((x + w) / ref_w),
            y2=_clamp01((y + h) / ref_h),
            preset=_legacy_mode_to_preset(mode),
            mode=mode,
            whitelist=_legacy_mode_to_whitelist(mode),
            psm=7,
        )
    return out


def _legacy_mode_to_preset(mode: str) -> str:
    if mode == "clock":
        return "clock"
    if mode == "digits":
        return "digits"
    return "default"


def _legacy_mode_to_whitelist(mode: str) -> str | None:
    if mode == "clock":
        return "0123456789:"
    if mode == "digits":
        return "0123456789"
    return None


def _default_whitelist(name: str, mode: str, preset: str) -> str | None:
    key = " ".join([name, mode, preset]).lower()
    if "clock" in key or "timer" in key:
        return "0123456789:"
    if "gold" in key:
        return "0123456789.kK,"
    if "kill" in key or "digit" in key or "count" in key or "tower" in key or "grub" in key:
        return "0123456789"
    return None


def region_to_box(region: Region, image_width: int, image_height: int) -> tuple[int, int, int, int]:
    x1 = int(round(region.x1 * image_width))
    y1 = int(round(region.y1 * image_height))
    x2 = int(round(region.x2 * image_width))
    y2 = int(round(region.y2 * image_height))
    x1 = max(0, min(image_width - 1, x1))
    y1 = max(0, min(image_height - 1, y1))
    x2 = max(x1 + 1, min(image_width, x2))
    y2 = max(y1 + 1, min(image_height, y2))
    return x1, y1, x2, y2
