from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def temporal_split_indices(
    dates: pd.Series, train_frac: float = 0.7, val_frac: float = 0.15
) -> TemporalSplit:
    """Split by sorted time order (no shuffling). Test is the latest slice."""
    order = np.argsort(pd.to_datetime(dates, errors="coerce").values)
    n = len(order)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val
    if n_test <= 0 or n_train <= 0:
        raise ValueError("Bad split sizes for dataset length; adjust fractions.")
    train_idx = order[:n_train]
    val_idx = order[n_train : n_train + n_val]
    test_idx = order[n_train + n_val :]
    return TemporalSplit(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def random_split_indices(n: int, train_frac: float, val_frac: float, seed: int) -> TemporalSplit:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]
    return TemporalSplit(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def group_temporal_split_row_indices(
    df: pd.DataFrame,
    *,
    group_col: str,
    time_col: str,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> TemporalSplit:
    """
    Split *groups* (e.g. match ids) by earliest time_col within the group.
    Every row belonging to a group shares the same split bucket.
    """
    if group_col not in df.columns or time_col not in df.columns:
        raise ValueError(f"Missing columns: need {group_col!r} and {time_col!r}")

    gcol = df[group_col].astype(str)
    t = pd.to_datetime(df[time_col], errors="coerce")
    first = pd.DataFrame({group_col: gcol, "_t": t}).groupby(group_col, sort=False)["_t"].min().sort_values()
    gids = first.index.astype(str).to_numpy()
    n = len(gids)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val
    if n_test <= 0 or n_train <= 0:
        raise ValueError("Bad split sizes for number of groups; adjust fractions.")

    train_g = set(gids[:n_train])
    val_g = set(gids[n_train : n_train + n_val])
    test_g = set(gids[n_train + n_val :])

    g = gcol.to_numpy()
    train_idx = np.flatnonzero(np.isin(g, list(train_g)))
    val_idx = np.flatnonzero(np.isin(g, list(val_g)))
    test_idx = np.flatnonzero(np.isin(g, list(test_g)))
    return TemporalSplit(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
