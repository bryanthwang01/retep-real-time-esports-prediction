#!/usr/bin/env python3
"""Generate synthetic team-game style rows so baselines run without external data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.config import repo_root


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000, help="Number of synthetic games")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (default: data/interim/synthetic_team_games.csv)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = repo_root()
    out = args.out or (root / "data/interim/synthetic_team_games.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    n = args.n

    # Date stream for temporal splitting
    start = np.datetime64("2023-01-01")
    days = rng.integers(0, 800, size=n)
    dates = start + days.astype("timedelta64[D]")

    # Latent "skill / state" drives outcomes and observed stats
    latent = rng.normal(0, 1, size=n)
    noise = rng.normal(0, 1, size=(n, 6))

    blue_kills = np.clip(5 + 8 * latent + 3 * noise[:, 0], 0, 40).round().astype(int)
    red_kills = np.clip(5 - 8 * latent + 3 * noise[:, 1], 0, 40).round().astype(int)
    blue_towers = np.clip(3 + 4 * latent + noise[:, 2], 0, 11).round().astype(int)
    red_towers = np.clip(3 - 4 * latent + noise[:, 3], 0, 11).round().astype(int)
    blue_dragons = np.clip(1 + 2 * latent + noise[:, 4], 0, 6).round().astype(int)
    red_dragons = np.clip(1 - 2 * latent + noise[:, 5], 0, 6).round().astype(int)
    duration_sec = rng.integers(1200, 2400, size=n)
    gold_diff_k = (30 * latent + rng.normal(0, 5, size=n)).round(1)

    logit = 0.9 * latent + 0.02 * (blue_kills - red_kills) + 0.03 * (gold_diff_k)
    p_blue = 1 / (1 + np.exp(-logit))
    blue_win = (rng.random(n) < p_blue).astype(int)

    df = pd.DataFrame(
        {
            "gameid": [f"syn-{i:06d}" for i in range(n)],
            "date": dates.astype(str),
            "duration_sec": duration_sec,
            "blue_kills": blue_kills,
            "red_kills": red_kills,
            "blue_towers": blue_towers,
            "red_towers": red_towers,
            "blue_dragons": blue_dragons,
            "red_dragons": red_dragons,
            "gold_diff_k": gold_diff_k,
            "blue_win": blue_win,
        }
    )
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
