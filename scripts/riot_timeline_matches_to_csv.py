#!/usr/bin/env python3
"""Fetch match + timeline for many ids and write long-format per-minute CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.riot_timeline import collect_timeline_dataset


def _read_ids(path: Path) -> list[str]:
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="americas")
    ap.add_argument("--match-ids-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/interim/riot_per_minute.csv"))
    ap.add_argument("--sleep", type=float, default=1.25, help="Sleep between match+timeline pairs")
    args = ap.parse_args()

    ids = _read_ids(args.match_ids_file)
    if not ids:
        raise SystemExit(
            f"No match ids found in {args.match_ids_file}\n"
            "Add one match id per line. Lines starting with '#' are ignored.\n"
            "Example: KR_1234567890  or  NA1_1234567890"
        )

    df = collect_timeline_dataset(ids, region=args.region, sleep_s=args.sleep)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows ({df['gameid'].nunique()} games) to {args.out}")


if __name__ == "__main__":
    main()
