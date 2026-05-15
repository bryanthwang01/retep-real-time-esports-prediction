#!/usr/bin/env python3
"""Print CSV shape, dtypes, and label/binary checks to wire configs/default.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--label", type=str, default=None, help="Column to treat as label")
    ap.add_argument("--rows", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    print(f"path: {args.csv}")
    print(f"shape: {df.shape[0]} rows x {df.shape[1]} cols")
    print("\ncolumns:")
    for c in df.columns:
        print(f"  - {c!r} ({df[c].dtype})")

    print(f"\nhead({args.rows}):")
    with pd.option_context("display.max_columns", 50, "display.width", 120):
        print(df.head(args.rows))

    if args.label:
        if args.label not in df.columns:
            raise SystemExit(f"Label column not found: {args.label}")
        y = pd.to_numeric(df[args.label], errors="coerce")
        uniq = np.unique(y.dropna().to_numpy())
        nan_rate = float(y.isna().mean())
        print(f"\nlabel={args.label!r} unique={uniq.tolist()} nan_rate={nan_rate:.4f}")
        if not set(map(float, uniq.tolist())) <= {0.0, 1.0}:
            print(
                "WARNING: label is not strictly 0/1 after coercion. "
                "Map wins to 1 and losses to 0 before training."
            )


if __name__ == "__main__":
    main()
