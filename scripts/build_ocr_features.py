#!/usr/bin/env python3
"""Build sanitized static feature rows from OCR extraction output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.vision.postprocess import (
    CORE_CLEAN_FIELDS,
    apply_temporal_consistency,
    postprocess_ocr_dataframe,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", type=Path, required=True)
    ap.add_argument("--outcomes", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--temporal_consistency",
        action="store_true",
        help="Treat all rows as one chronological sequence unless --sequence_col is provided.",
    )
    ap.add_argument(
        "--sequence_col",
        default=None,
        help="Column used to group independent chronological sequences, e.g. match_id.",
    )
    args = ap.parse_args()

    ocr = _read_table(args.ocr)
    out = postprocess_ocr_dataframe(ocr)
    out = _maybe_apply_temporal_consistency(out, args.temporal_consistency, args.sequence_col)
    if args.outcomes:
        outcomes = _read_table(args.outcomes)
        out = _join_outcomes(out, outcomes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_table(out, args.output)
    _print_summary(ocr, out, args.output)


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    return pd.read_csv(path)


def _write_table(df: pd.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif suffix == ".jsonl":
        with path.open("w", encoding="utf-8") as f:
            for row in df.to_dict(orient="records"):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif suffix == ".json":
        path.write_text(json.dumps(df.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def _maybe_apply_temporal_consistency(
    df: pd.DataFrame,
    temporal_consistency: bool,
    sequence_col: str | None,
) -> pd.DataFrame:
    if sequence_col:
        if sequence_col not in df.columns:
            raise SystemExit(f"--sequence_col `{sequence_col}` was not found in OCR features.")
        print(f"Applying temporal consistency grouped by `{sequence_col}`.")
        return apply_temporal_consistency(df, group_col=sequence_col)

    if temporal_consistency:
        print(
            "Warning: applying temporal consistency to the entire CSV as one sequence. "
            "Use this only when all rows are from the same match/chronological sequence."
        )
        return apply_temporal_consistency(df, group_col=None)

    if "match_id" in df.columns and df["match_id"].notna().any():
        print("Applying temporal consistency grouped by `match_id`.")
        return apply_temporal_consistency(df, group_col="match_id")

    return df


def _join_outcomes(features: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    outcomes = outcomes.copy()
    outcomes["blue_win"] = _derive_blue_win(outcomes)

    if "image_path" in features.columns and "image_path" in outcomes.columns:
        left = features.copy()
        left = left.drop(columns=["blue_win"], errors="ignore")
        right = outcomes.copy()
        left["image_path_key"] = left["image_path"].map(lambda p: Path(str(p)).name)
        right["image_path_key"] = right["image_path"].map(lambda p: Path(str(p)).name)
        keep_cols = ["image_path_key", "blue_win"]
        joined = left.merge(right[keep_cols].dropna(subset=["blue_win"]), on="image_path_key", how="left")
        return joined.drop(columns=["image_path_key"], errors="ignore")

    if "match_id" in features.columns and "match_id" in outcomes.columns:
        features = features.drop(columns=["blue_win"], errors="ignore")
        keep_cols = ["match_id", "blue_win"]
        return features.merge(outcomes[keep_cols].dropna(subset=["blue_win"]), on="match_id", how="left")

    print("No image_path or match_id join key found for outcomes; writing features without labels.")
    features = features.copy()
    features["blue_win"] = pd.NA
    return features


def _derive_blue_win(outcomes: pd.DataFrame) -> pd.Series:
    if "blue_win" in outcomes.columns:
        return pd.to_numeric(outcomes["blue_win"], errors="coerce")
    if "winner" not in outcomes.columns:
        return pd.Series(pd.NA, index=outcomes.index, dtype="Float64")

    def convert(value):
        text = str(value).strip().lower()
        if text in {"blue", "1", "true", "yes"}:
            return 1
        if text in {"red", "0", "false", "no"}:
            return 0
        return pd.NA

    return outcomes["winner"].map(convert)


def _print_summary(input_df: pd.DataFrame, output_df: pd.DataFrame, output_path: Path) -> None:
    print(f"Input rows: {len(input_df)}")
    print(f"Output rows: {len(output_df)}")
    print("Missing rates:")
    for col in CORE_CLEAN_FIELDS:
        if col in output_df.columns:
            print(f"  {col}: {output_df[col].isna().mean():.3f}")
    suspicious = int(pd.to_numeric(output_df.get("ocr_suspicious", 0), errors="coerce").fillna(0).sum())
    print(f"Suspicious rows: {suspicious}")
    if "blue_win" in output_df.columns:
        labeled = int(output_df["blue_win"].notna().sum())
        print(f"Labeled rows: {labeled}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
