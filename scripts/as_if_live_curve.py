#!/usr/bin/env python3
"""
As-if-live: for one match, output P(blue wins) over in-game minutes.

Provide either:
  (A) --match-id + --region  (fetches match + timeline), or
  (B) --per-minute-csv + --match-id  (uses existing long CSV)

Requires a model bundle saved by scripts/train_temporal_snapshot.py (--save-model).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.riot_timeline import (
    fetch_match_v5_requests,
    fetch_timeline_v5,
    require_api_key,
    timeline_to_per_minute_rows,
)


def _align_X(rows: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    missing = [c for c in feature_names if c not in rows.columns]
    if missing:
        raise SystemExit(f"Rows missing columns required by model: {missing}")
    return rows[feature_names].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True, help="Joblib from train_temporal_snapshot.py")
    ap.add_argument("--match-id", type=str, required=True)
    ap.add_argument("--region", default="americas")
    ap.add_argument("--per-minute-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("data/interim/as_if_live_curve.csv"))
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    feature_names = list(bundle.get("feature_names") or [])
    if not feature_names:
        raise SystemExit("Model bundle missing feature_names")

    if args.per_minute_csv:
        df = pd.read_csv(args.per_minute_csv)
        rows = df[df["gameid"].astype(str) == str(args.match_id)].copy()
        if rows.empty:
            raise SystemExit(f"No rows for gameid={args.match_id!r} in {args.per_minute_csv}")
    else:
        key = require_api_key()
        m = fetch_match_v5_requests(args.match_id, region=args.region, api_key=key)
        tl = fetch_timeline_v5(args.match_id, region=args.region, api_key=key)
        rows = pd.DataFrame(timeline_to_per_minute_rows(m, tl))

    X = _align_X(rows, feature_names)
    proba = model.predict_proba(X)[:, 1]
    out = pd.DataFrame(
        {
            "gameid": rows["gameid"].astype(str).to_numpy(),
            "minute": rows["minute"].to_numpy(),
            "p_blue_win": proba,
            "blue_win_final": rows["blue_win"].iloc[0],
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(out)} frames)")


if __name__ == "__main__":
    main()
