#!/usr/bin/env python3
"""Train a small static baseline on sanitized OCR screenshot features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.vision.postprocess import STATIC_OCR_FEATURE_COLUMNS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--label", default="blue_win")
    ap.add_argument("--predictions", type=Path, default=Path("data/interim/ocr_static_predictions.csv"))
    args = ap.parse_args()

    df = _read_table(args.features)
    if args.label not in df.columns:
        raise SystemExit(
            f"Label column `{args.label}` not found in {args.features}. "
            "Build features with `--outcomes data/ocr_outcomes.csv` or add labels first."
        )

    labeled = df[df[args.label].notna()].copy()
    if labeled.empty:
        raise SystemExit(f"No nonmissing labels found in `{args.label}`.")

    y = pd.to_numeric(labeled[args.label], errors="coerce")
    labeled = labeled[y.notna()].copy()
    y = y[y.notna()].astype(int)
    if len(labeled) < 2 or y.nunique() < 2:
        raise SystemExit("Need at least two labeled rows with both classes for baseline evaluation.")

    feature_cols = [c for c in STATIC_OCR_FEATURE_COLUMNS if c in labeled.columns]
    if not feature_cols:
        raise SystemExit("No static OCR feature columns found. Run scripts/build_ocr_features.py first.")

    X = labeled[feature_cols].apply(pd.to_numeric, errors="coerce")
    usable = X.notna().sum(axis=1) >= 3
    X = X[usable]
    y = y[usable]
    labeled = labeled[usable].copy()
    if len(labeled) < 2 or y.nunique() < 2:
        raise SystemExit("Not enough labeled rows with usable feature data after filtering.")

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]
    )

    print(f"Labeled rows: {len(labeled)}")
    print(f"Feature columns: {feature_cols}")
    if len(labeled) < 30 or int(y.value_counts().min()) < 2:
        print("Dataset has fewer than 30 labeled rows; metrics are for sanity checking only.")
        _small_data_eval(model, X, y, labeled, args.predictions)
    else:
        _train_test_eval(model, X, y, labeled, args.predictions)


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    return pd.read_csv(path)


def _small_data_eval(model: Pipeline, X: pd.DataFrame, y: pd.Series, rows: pd.DataFrame, pred_path: Path) -> None:
    min_class = int(y.value_counts().min())
    if min_class >= 2 and len(y) >= 4:
        folds = min(5, min_class)
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        _print_metrics("cross_val", y.to_numpy(), proba)
        _write_predictions(rows, y, proba, pred_path)
    else:
        print("Too few examples per class for cross-validation; fitting model only, no reliable metrics.")
        model.fit(X, y)
        proba = model.predict_proba(X)[:, 1]
        _write_predictions(rows, y, proba, pred_path)


def _train_test_eval(model: Pipeline, X: pd.DataFrame, y: pd.Series, rows: pd.DataFrame, pred_path: Path) -> None:
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X,
        y,
        rows.index,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    _print_metrics("test", y_te.to_numpy(), proba)
    _write_predictions(rows.loc[idx_te], y_te, proba, pred_path)


def _print_metrics(name: str, y_true: np.ndarray, proba: np.ndarray) -> None:
    pred = (proba >= 0.5).astype(int)
    print(
        f"{name} accuracy={accuracy_score(y_true, pred):.3f} "
        f"brier={brier_score_loss(y_true, proba):.4f}"
    )
    try:
        print(f"{name} roc_auc={roc_auc_score(y_true, proba):.3f}")
    except ValueError:
        print(f"{name} roc_auc=n/a")
    try:
        print(f"{name} log_loss={log_loss(y_true, proba, labels=[0, 1]):.4f}")
    except ValueError:
        print(f"{name} log_loss=n/a")


def _write_predictions(rows: pd.DataFrame, y: pd.Series, proba: np.ndarray, path: Path) -> None:
    out = pd.DataFrame(
        {
            "image_path": rows.get("image_path"),
            "match_id": rows.get("match_id"),
            "blue_win": y.to_numpy(),
            "pred_blue_win_proba": proba,
            "pred_blue_win": (proba >= 0.5).astype(int),
        },
        index=rows.index,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Wrote predictions: {path}")


if __name__ == "__main__":
    main()
