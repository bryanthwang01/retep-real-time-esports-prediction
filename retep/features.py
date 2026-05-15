from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class XY:
    X: pd.DataFrame
    y: np.ndarray
    feature_names: list[str]


def _first_present_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def build_xy(
    df: pd.DataFrame,
    *,
    label_candidates: list[str],
    id_candidates: list[str],
    time_candidates: list[str],
) -> XY:
    """Pick label column, drop ids/time, use all remaining numeric columns as features."""
    label_col = _first_present_column(df, label_candidates)
    if label_col is None:
        raise ValueError(
            f"No label column found. Tried {label_candidates}. Columns: {list(df.columns)}"
        )

    y_raw = df[label_col]
    y = pd.to_numeric(y_raw, errors="coerce")
    y = y.to_numpy(dtype=float)
    uniq = np.unique(y[~np.isnan(y)])
    if not set(uniq.tolist()) <= {0.0, 1.0}:
        raise ValueError(
            f"Label must be binary in {{0,1}} after coercion; got unique={uniq[:10]}"
        )

    drop_cols = {label_col}
    id_col = _first_present_column(df, id_candidates)
    if id_col:
        drop_cols.add(id_col)
    time_col = _first_present_column(df, time_candidates)
    if time_col:
        drop_cols.add(time_col)

    X = df.drop(columns=list(drop_cols), errors="ignore")
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    X = X[num_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return XY(X=X, y=y.astype(int), feature_names=list(X.columns))
