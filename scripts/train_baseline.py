#!/usr/bin/env python3
"""Train/evaluate baseline classifiers (logistic regression + random forest)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.config import load_yaml, repo_root
from retep.features import build_xy
from retep.models import compute_metrics, logistic_model, rf_model, reliability_bins
from retep.splits import random_split_indices, temporal_split_indices


def _pick_csv(cfg: dict, override: Path | None) -> Path:
    root = repo_root()
    if override:
        return Path(override)
    primary = cfg["dataset"].get("primary_csv")
    if primary:
        return root / primary
    return root / Path(cfg["paths"]["synthetic_csv"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--csv", type=Path, default=None, help="Override training CSV path")
    ap.add_argument(
        "--split",
        choices=["temporal", "random"],
        default="temporal",
        help="Use temporal split on `date` column if present; else random.",
    )
    ap.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="If set, save only the logistic regression pipeline bundle for inference demos.",
    )
    args = ap.parse_args()

    root = repo_root()
    cfg_path = args.config or (root / "configs/default.yaml")
    cfg = load_yaml(cfg_path)

    csv_path = _pick_csv(cfg, args.csv)
    if not csv_path.exists():
        raise SystemExit(
            f"CSV not found: {csv_path}\n"
            "Run: python scripts/make_synthetic_data.py\n"
            "Or download a dataset into data/raw/ and set dataset.primary_csv in configs/default.yaml"
        )

    df = pd.read_csv(csv_path)
    col_cfg = cfg["columns"]
    xy = build_xy(
        df,
        label_candidates=list(col_cfg["label"]),
        id_candidates=list(col_cfg["id"]),
        time_candidates=list(col_cfg["time"]),
    )

    time_col = None
    for cand in col_cfg["time"]:
        if cand in df.columns:
            time_col = cand
            break
        lower = {c.lower(): c for c in df.columns}
        if cand.lower() in lower:
            time_col = lower[cand.lower()]
            break

    rs = int(cfg["model"]["random_state"])
    tf = float(cfg["model"]["temporal_split"]["train"])
    vf = float(cfg["model"]["temporal_split"]["val"])

    if args.split == "temporal" and time_col is not None:
        split = temporal_split_indices(df[time_col], train_frac=tf, val_frac=vf)
    else:
        if args.split == "temporal" and time_col is None:
            print("No date column found; falling back to random split.")
        split = random_split_indices(len(df), train_frac=tf, val_frac=vf, seed=rs)

    def slice_xy(idxs: np.ndarray):
        return xy.X.iloc[idxs], xy.y[idxs]

    X_tr, y_tr = slice_xy(split.train_idx)
    X_va, y_va = slice_xy(split.val_idx)
    X_te, y_te = slice_xy(split.test_idx)

    models = {
        "logistic": logistic_model(rs),
        "random_forest": rf_model(rs),
    }

    for name, model in models.items():
        model.fit(X_tr, y_tr)
        proba_va = model.predict_proba(X_va)[:, 1]
        proba_te = model.predict_proba(X_te)[:, 1]
        m_va = compute_metrics(y_va, proba_va)
        m_te = compute_metrics(y_te, proba_te)
        print(f"\n== {name} ==")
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
        prob_true, prob_pred = reliability_bins(y_te, proba_te, n_bins=10)
        print("reliability (test): prob_pred bins ~", np.round(prob_pred, 3))
        print("                    prob_true    ~", np.round(prob_true, 3))

        if args.save_model and name == "logistic":
            bundle = {
                "model": model,
                "feature_names": list(xy.X.columns),
                "kind": "tabular_logreg",
            }
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, args.save_model)
            print(f"Saved bundle to {args.save_model}")


if __name__ == "__main__":
    main()
