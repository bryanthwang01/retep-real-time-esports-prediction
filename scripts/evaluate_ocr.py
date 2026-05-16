#!/usr/bin/env python3
"""Compare OCR feature output against manually labeled screenshot rows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


NUMERIC_FIELDS = [
    "game_clock_seconds",
    "blue_team_kills",
    "red_team_kills",
    "blue_gold",
    "red_gold",
    "blue_towers",
    "red_towers",
    "blue_dragons",
    "red_dragons",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--worst", type=int, default=5)
    args = ap.parse_args()

    pred = _read_table(args.pred)
    labels = _read_table(args.labels)
    merged = _merge_on_image_path(pred, labels)
    if merged.empty:
        raise SystemExit("No matching image_path rows between predictions and labels.")

    print(f"Matched rows: {len(merged)}")
    for field in NUMERIC_FIELDS:
        label_col = _label_col(labels, field)
        if label_col is None or field not in pred.columns:
            continue
        p = pd.to_numeric(merged[field], errors="coerce")
        y = pd.to_numeric(merged[f"{label_col}__label"], errors="coerce")
        mask = y.notna()
        if mask.sum() == 0:
            continue
        parsed = p[mask].notna()
        exact = (p[mask] == y[mask]).mean()
        mae = (p[mask] - y[mask]).abs().mean()
        failure = 1.0 - parsed.mean()
        print(
            f"{field}: exact={exact:.3f} mae={mae:.3f} "
            f"parse_failure={failure:.3f} labeled={int(mask.sum())}"
        )
        _print_worst(merged.loc[mask], field, f"{label_col}__label", args.worst)


def _read_table(path: Path) -> pd.DataFrame:
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    return pd.read_csv(path)


def _merge_on_image_path(pred: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    if "image_path" not in pred.columns or "image_path" not in labels.columns:
        raise SystemExit("Both pred and labels must include an image_path column.")
    pred = pred.copy()
    labels = labels.copy()
    pred["image_path_key"] = pred["image_path"].map(lambda p: Path(str(p)).name)
    labels["image_path_key"] = labels["image_path"].map(lambda p: Path(str(p)).name)
    label_cols = {c: f"{c}__label" for c in labels.columns if c != "image_path_key"}
    labels = labels.rename(columns=label_cols)
    return pred.merge(labels, on="image_path_key", how="inner")


def _label_col(labels: pd.DataFrame, pred_field: str) -> str | None:
    if pred_field in labels.columns:
        return pred_field
    aliases = {
        "game_clock_seconds": ["game_time_sec", "game_clock", "clock_seconds"],
    }
    for cand in aliases.get(pred_field, []):
        if cand in labels.columns:
            return cand
    return None


def _print_worst(df: pd.DataFrame, pred_col: str, label_col: str, n: int) -> None:
    import pandas as pd

    tmp = df[["image_path", pred_col, label_col]].copy()
    tmp[pred_col] = pd.to_numeric(tmp[pred_col], errors="coerce")
    tmp[label_col] = pd.to_numeric(tmp[label_col], errors="coerce")
    tmp["abs_error"] = (tmp[pred_col] - tmp[label_col]).abs()
    tmp = tmp.sort_values("abs_error", ascending=False).head(n)
    if tmp["abs_error"].notna().any():
        print(tmp.to_string(index=False))


if __name__ == "__main__":
    main()
