from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


CORE_CLEAN_FIELDS = [
    "game_clock_seconds_clean",
    "blue_gold_clean",
    "red_gold_clean",
    "blue_team_kills_clean",
    "red_team_kills_clean",
]


STATIC_OCR_FEATURE_COLUMNS = [
    "game_clock_seconds_clean",
    "game_minute",
    "blue_gold_clean",
    "red_gold_clean",
    "gold_diff_clean",
    "blue_team_kills_clean",
    "red_team_kills_clean",
    "kill_diff_clean",
    "total_gold_clean",
    "total_kills_clean",
    "blue_gold_missing",
    "red_gold_missing",
    "blue_kills_missing",
    "red_kills_missing",
    "ocr_quality_score",
    "blue_grubs_clean",
    "red_grubs_clean",
    "grubs_diff_clean",
    "blue_dragons_clean",
    "red_dragons_clean",
    "dragons_diff_clean",
]


@dataclass(frozen=True)
class CleanValue:
    value: float
    flags: list[str]


def postprocess_ocr_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Append sanitized OCR feature columns while preserving raw OCR output."""
    rows = [postprocess_ocr_row(row) for _, row in df.iterrows()]
    clean = pd.DataFrame(rows, index=df.index)
    out = df.copy()
    for col in clean.columns:
        out[col] = clean[col]
    return out


def apply_temporal_consistency(df: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """
    Flag obvious chronological OCR inconsistencies in already-cleaned columns.

    Use this only when rows are known to be chronological frames from the same
    match, or when `group_col` separates independent match sequences.
    """
    out = df.copy()
    if group_col is not None:
        if group_col not in out.columns:
            raise ValueError(f"Temporal sequence column not found: {group_col}")
        for _, group in out[out[group_col].notna()].groupby(group_col, sort=False):
            out = _apply_temporal_group(out, list(group.index))
        return _recompute_postprocess_columns(out)

    out = _apply_temporal_group(out, list(out.index))
    return _recompute_postprocess_columns(out)


def postprocess_ocr_row(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    raw = dict(row)
    flags: list[str] = []

    clock = _clean_clock(raw.get("game_clock_seconds"), flags)
    game_minute = clock / 60.0 if not np.isnan(clock) else np.nan

    blue_gold = _clean_gold(raw.get("blue_gold"), clock, "blue_gold", flags)
    red_gold = _clean_gold(raw.get("red_gold"), clock, "red_gold", flags)
    blue_kills = _clean_kills(raw.get("blue_team_kills"), clock, "blue_team_kills", flags)
    red_kills = _clean_kills(raw.get("red_team_kills"), clock, "red_team_kills", flags)
    blue_grubs = _clean_optional_count(raw.get("blue_grubs"), max_value=6)
    red_grubs = _clean_optional_count(raw.get("red_grubs"), max_value=6)
    blue_dragons = _clean_optional_count(raw.get("blue_dragons"), max_value=4)
    red_dragons = _clean_optional_count(raw.get("red_dragons"), max_value=4)

    out: dict[str, Any] = {
        "game_clock_seconds_clean": clock,
        "game_minute": game_minute,
        "blue_gold_clean": blue_gold,
        "red_gold_clean": red_gold,
        "blue_team_kills_clean": blue_kills,
        "red_team_kills_clean": red_kills,
        "blue_grubs_clean": blue_grubs,
        "red_grubs_clean": red_grubs,
        "blue_dragons_clean": blue_dragons,
        "red_dragons_clean": red_dragons,
        "blue_gold_missing": int(np.isnan(blue_gold)),
        "red_gold_missing": int(np.isnan(red_gold)),
        "blue_kills_missing": int(np.isnan(blue_kills)),
        "red_kills_missing": int(np.isnan(red_kills)),
    }

    out["gold_diff_clean"] = _diff(blue_gold, red_gold)
    out["kill_diff_clean"] = _diff(blue_kills, red_kills)
    out["total_gold_clean"] = _sum2(blue_gold, red_gold)
    out["total_kills_clean"] = _sum2(blue_kills, red_kills)
    out["blue_gold_per_min"] = _per_min(blue_gold, game_minute)
    out["red_gold_per_min"] = _per_min(red_gold, game_minute)
    out["grubs_diff_clean"] = _diff(blue_grubs, red_grubs)
    out["dragons_diff_clean"] = _diff(blue_dragons, red_dragons)

    missing_count = sum(int(np.isnan(out[field])) for field in CORE_CLEAN_FIELDS)
    suspicious_flags = [flag for flag in flags if not flag.endswith("_missing")]
    quality = 1.0 - 0.15 * missing_count - 0.10 * len(suspicious_flags)
    out["ocr_quality_score"] = float(min(1.0, max(0.0, quality)))
    out["ocr_suspicious"] = int(bool(suspicious_flags))
    out["ocr_flags"] = ";".join(flags)
    return out


def _clean_clock(value: Any, flags: list[str]) -> float:
    seconds = _to_float(value)
    if np.isnan(seconds):
        flags.append("game_clock_missing")
        return np.nan
    if seconds < 0 or seconds > 4200:
        flags.append("implausible_game_clock")
        return np.nan
    return seconds


def _clean_gold(value: Any, clock: float, side: str, flags: list[str]) -> float:
    gold = _to_float(value)
    if np.isnan(gold):
        flags.append(f"{side}_missing")
        return np.nan

    if gold < 0 or gold > 150000:
        flags.append(f"{side}_implausible_gold")
        return np.nan

    if not np.isnan(clock):
        if clock < 600 and gold > 20000:
            gold = gold / 10.0
            flags.append(f"{side}_early_gold_scaled_down")
        elif clock < 900 and gold > 30000:
            gold = gold / 10.0
            flags.append(f"{side}_early_gold_scaled_down")

    if gold < 0 or gold > 150000:
        flags.append(f"{side}_implausible_gold")
        return np.nan
    return gold


def _clean_kills(value: Any, clock: float, side: str, flags: list[str]) -> float:
    kills = _to_float(value)
    if np.isnan(kills):
        flags.append(f"{side}_missing")
        return np.nan
    if kills < 0 or kills > 80:
        flags.append(f"{side}_implausible_kill")
        return np.nan

    if not np.isnan(clock):
        if clock <= 600 and kills > 15:
            flags.append(f"{side}_early_kill_implausible")
            return np.nan
        if clock < 900 and kills > 25:
            flags.append(f"{side}_midgame_kill_implausible")
            return np.nan
    return kills


def _clean_optional_count(value: Any, *, max_value: int) -> float:
    count = _to_float(value)
    if np.isnan(count):
        return np.nan
    if count < 0 or count > max_value:
        return np.nan
    return count


def _to_float(value: Any) -> float:
    if value is None:
        return np.nan
    converted = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(converted):
        return np.nan
    return float(converted)


def _diff(left: float, right: float) -> float:
    if np.isnan(left) or np.isnan(right):
        return np.nan
    return left - right


def _sum2(left: float, right: float) -> float:
    if np.isnan(left) or np.isnan(right):
        return np.nan
    return left + right


def _per_min(value: float, game_minute: float) -> float:
    if np.isnan(value) or np.isnan(game_minute):
        return np.nan
    return value / max(game_minute, 1e-6)


def _apply_temporal_group(df: pd.DataFrame, indices: list) -> pd.DataFrame:
    if len(indices) < 3:
        return df
    ordered = _ordered_indices(df, indices)
    ordered = _indices_with_valid_clock(df, ordered)
    if len(ordered) < 3:
        return df
    for col in ("blue_gold_clean", "red_gold_clean"):
        df = _flag_gold_drops(df, ordered, col)
    for col in ("blue_team_kills_clean", "red_team_kills_clean"):
        df = _flag_kill_spikes(df, ordered, col)
    return df


def _ordered_indices(df: pd.DataFrame, indices: list) -> list:
    if "game_clock_seconds_clean" not in df.columns:
        return indices
    clocks = pd.to_numeric(df.loc[indices, "game_clock_seconds_clean"], errors="coerce")
    if clocks.notna().any():
        return list(clocks.sort_values(kind="mergesort", na_position="last").index)
    return indices


def _indices_with_valid_clock(df: pd.DataFrame, indices: list) -> list:
    if "game_clock_seconds_clean" not in df.columns:
        return indices
    clocks = pd.to_numeric(df.loc[indices, "game_clock_seconds_clean"], errors="coerce")
    return list(clocks[clocks.notna()].index)


def _flag_gold_drops(df: pd.DataFrame, ordered: list, col: str) -> pd.DataFrame:
    values = pd.to_numeric(df.loc[ordered, col], errors="coerce")
    for pos, idx in enumerate(ordered):
        current = values.loc[idx]
        if pd.isna(current):
            continue
        prev = _nearest_valid(values, ordered, pos, direction=-1)
        nxt = _nearest_valid(values, ordered, pos, direction=1)
        if prev is None:
            continue
        prev_value = float(prev)
        if current < prev_value - 3000:
            if nxt is None or float(nxt) >= prev_value - 1000:
                df.loc[idx, col] = np.nan
                _append_flag(df, idx, f"{col.removesuffix('_clean')}_temporal_drop")
    return df


def _flag_kill_spikes(df: pd.DataFrame, ordered: list, col: str) -> pd.DataFrame:
    values = pd.to_numeric(df.loc[ordered, col], errors="coerce")
    clocks = pd.to_numeric(df.loc[ordered, "game_clock_seconds_clean"], errors="coerce")
    for pos, idx in enumerate(ordered):
        current = values.loc[idx]
        if pd.isna(current):
            continue
        prev_values = values.loc[ordered[:pos]].dropna()
        future_values = values.loc[ordered[pos + 1 :]].dropna()
        prev = _nearest_valid(values, ordered, pos, direction=-1)
        nxt = _nearest_valid(values, ordered, pos, direction=1)

        spike = False
        if prev is not None and nxt is not None:
            spike = current > float(prev) + 10 and float(nxt) <= float(prev) + 2
        if not spike and not prev_values.empty and not future_values.empty:
            baseline = float(prev_values.min())
            spike = current > baseline + 10 and float(future_values.min()) <= baseline + 2

        clock = clocks.loc[idx]
        if not spike and pd.notna(clock) and clock < 900 and current > 15:
            near_values = []
            if prev is not None:
                near_values.append(float(prev))
            if nxt is not None:
                near_values.append(float(nxt))
            spike = bool(near_values) and max(near_values) <= 5

        if spike:
            df.loc[idx, col] = np.nan
            _append_flag(df, idx, f"{col.removesuffix('_clean')}_temporal_spike")
    return df


def _nearest_valid(values: pd.Series, ordered: list, pos: int, *, direction: int) -> float | None:
    search = range(pos - 1, -1, -1) if direction < 0 else range(pos + 1, len(ordered))
    for j in search:
        value = values.loc[ordered[j]]
        if pd.notna(value):
            return float(value)
    return None


def _append_flag(df: pd.DataFrame, idx, flag: str) -> None:
    flags = _split_flags(df.at[idx, "ocr_flags"] if "ocr_flags" in df.columns else "")
    if flag not in flags:
        flags.append(flag)
    df.at[idx, "ocr_flags"] = ";".join(flags)


def _split_flags(value: Any) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part for part in str(value).split(";") if part]


def _recompute_postprocess_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "game_clock_seconds_clean" in out.columns:
        clock = pd.to_numeric(out["game_clock_seconds_clean"], errors="coerce")
        out["game_minute"] = clock / 60.0

    out["blue_gold_missing"] = _missing_indicator(out, "blue_gold_clean")
    out["red_gold_missing"] = _missing_indicator(out, "red_gold_clean")
    out["blue_kills_missing"] = _missing_indicator(out, "blue_team_kills_clean")
    out["red_kills_missing"] = _missing_indicator(out, "red_team_kills_clean")

    out["gold_diff_clean"] = _numeric_col(out, "blue_gold_clean") - _numeric_col(out, "red_gold_clean")
    out["kill_diff_clean"] = _numeric_col(out, "blue_team_kills_clean") - _numeric_col(out, "red_team_kills_clean")
    out["total_gold_clean"] = _numeric_col(out, "blue_gold_clean") + _numeric_col(out, "red_gold_clean")
    out["total_kills_clean"] = _numeric_col(out, "blue_team_kills_clean") + _numeric_col(out, "red_team_kills_clean")
    out["grubs_diff_clean"] = _numeric_col(out, "blue_grubs_clean") - _numeric_col(out, "red_grubs_clean")
    out["dragons_diff_clean"] = _numeric_col(out, "blue_dragons_clean") - _numeric_col(out, "red_dragons_clean")

    minute = _numeric_col(out, "game_minute").clip(lower=1e-6)
    out["blue_gold_per_min"] = _numeric_col(out, "blue_gold_clean") / minute
    out["red_gold_per_min"] = _numeric_col(out, "red_gold_clean") / minute

    if "ocr_flags" not in out.columns:
        out["ocr_flags"] = ""
    out["ocr_flags"] = out.apply(_refresh_missing_flags, axis=1)
    out["ocr_suspicious"] = out["ocr_flags"].map(lambda v: int(any(not flag.endswith("_missing") for flag in _split_flags(v))))
    out["ocr_quality_score"] = out.apply(_quality_from_row, axis=1)
    return out


def _missing_indicator(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(1, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").isna().astype(int)


def _numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _refresh_missing_flags(row: pd.Series) -> str:
    flags = [flag for flag in _split_flags(row.get("ocr_flags")) if not flag.endswith("_missing")]
    missing_map = {
        "game_clock_seconds_clean": "game_clock_missing",
        "blue_gold_clean": "blue_gold_missing",
        "red_gold_clean": "red_gold_missing",
        "blue_team_kills_clean": "blue_team_kills_missing",
        "red_team_kills_clean": "red_team_kills_missing",
    }
    for col, flag in missing_map.items():
        if pd.isna(pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]) and flag not in flags:
            flags.append(flag)
    return ";".join(flags)


def _quality_from_row(row: pd.Series) -> float:
    missing_count = 0
    for field in CORE_CLEAN_FIELDS:
        value = pd.to_numeric(pd.Series([row.get(field)]), errors="coerce").iloc[0]
        missing_count += int(pd.isna(value))
    suspicious_flags = [flag for flag in _split_flags(row.get("ocr_flags")) if not flag.endswith("_missing")]
    quality = 1.0 - 0.15 * missing_count - 0.10 * len(suspicious_flags)
    return float(min(1.0, max(0.0, quality)))
