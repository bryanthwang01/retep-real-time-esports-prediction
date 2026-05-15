#!/usr/bin/env python3
"""
Train a snapshot model on per-minute rows (leak-safe: split by gameid + date).

Example:
  python scripts/riot_timeline_matches_to_csv.py --match-ids-file data/raw/match_ids.txt
  python scripts/train_temporal_snapshot.py --csv data/interim/riot_per_minute.csv --save-model data/interim/temporal_logreg.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.config import load_yaml, repo_root
from retep.features import build_xy
from retep.models import compute_metrics, logistic_model
from retep.splits import group_temporal_split_row_indices


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--save-model", type=Path, default=None)
    args = ap.parse_args()

    root = repo_root()
    cfg = load_yaml(args.config or (root / "configs/default.yaml"))

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise SystemExit(
            f"CSV not found: {csv_path}\n"
            "Create it first (this takes a while — 2 API calls per match):\n"
            "  python scripts/riot_timeline_matches_to_csv.py --region americas \\\n"
            "      --match-ids-file data/raw/match_ids_challenger_na1.txt\n"
            "Default output: data/interim/riot_per_minute.csv"
        )

    df = pd.read_csv(csv_path)
    xy = build_xy(
        df,
        label_candidates=list(cfg["columns"]["label"]),
        id_candidates=list(cfg["columns"]["id"]),
        time_candidates=list(cfg["columns"]["time"]),
    )

    split = group_temporal_split_row_indices(
        df,
        group_col="gameid",
        time_col="date",
        train_frac=float(cfg["model"]["temporal_split"]["train"]),
        val_frac=float(cfg["model"]["temporal_split"]["val"]),
    )

    rs = int(cfg["model"]["random_state"])
    X_tr, y_tr = xy.X.iloc[split.train_idx], xy.y[split.train_idx]
    X_va, y_va = xy.X.iloc[split.val_idx], xy.y[split.val_idx]
    X_te, y_te = xy.X.iloc[split.test_idx], xy.y[split.test_idx]

    model = logistic_model(rs)
    model.fit(X_tr, y_tr)
    proba_va = model.predict_proba(X_va)[:, 1]
    proba_te = model.predict_proba(X_te)[:, 1]
    m_va = compute_metrics(y_va, proba_va)
    m_te = compute_metrics(y_te, proba_te)
    print(
        "valid  acc={:.3f} auc={} logloss={:.4f} brier={:.4f}".format(
            m_va.accuracy,
            f"{m_va.roc_auc:.3f}" if m_va.roc_auc is not None else "n/a",
            m_va.log_loss,
            m_va.brier,
        )
    )
    print(
        "test   acc={:.3f} auc={} logloss={:.4f} brier={:.4f}".format(
            m_te.accuracy,
            f"{m_te.roc_auc:.3f}" if m_te.roc_auc is not None else "n/a",
            m_te.log_loss,
            m_te.brier,
        )
    )

    if args.save_model:
        bundle = {
            "model": model,
            "feature_names": list(xy.X.columns),
            "kind": "temporal_per_minute_logreg",
        }
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, args.save_model)
        meta = args.save_model.with_suffix(".json")
        meta.write_text(
            json.dumps({"feature_names": bundle["feature_names"], "kind": bundle["kind"]}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved {args.save_model} (+ {meta.name})")


if __name__ == "__main__":
    main()
