#!/usr/bin/env python3
"""
Fetch many match-v5 JSONs and write one tabular CSV row per match.

1) Put match IDs (one per line) into a text file, e.g. data/raw/match_ids.txt
2) export RIOT_API_KEY="RGAPI-..."
3) python scripts/riot_matches_to_csv.py --region americas --match-ids-file data/raw/match_ids.txt

Then point configs/default.yaml dataset.primary_csv to the output CSV and run:
  python scripts/train_baseline.py --csv data/interim/riot_match_rows.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.riot_match import fetch_many_with_sleep, match_payload_to_row


def _read_match_ids(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    ids: list[str] = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        ids.append(s)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="americas")
    ap.add_argument("--match-ids-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/interim/riot_match_rows.csv"))
    ap.add_argument(
        "--sleep",
        type=float,
        default=1.15,
        help="Seconds between API calls (rate limit courtesy).",
    )
    ap.add_argument(
        "--save-json-dir",
        type=Path,
        default=None,
        help="If set, save each successful payload as <dir>/<matchId>.json",
    )
    args = ap.parse_args()

    match_ids = _read_match_ids(args.match_ids_file)
    if not match_ids:
        raise SystemExit(
            f"No match ids found in {args.match_ids_file}\n"
            "Add one match id per line. Lines starting with '#' are ignored.\n"
            "Example (no # prefix): KR_1234567890  or  NA1_1234567890\n"
            "Use the routing region that matches your ids (--region americas|asia|europe)."
        )

    results = fetch_many_with_sleep(match_ids, region=args.region, sleep_s=args.sleep)

    rows: list[dict] = []
    errors = 0
    for r in results:
        if r.error or not r.payload:
            errors += 1
            print(f"[skip] {r.match_id}: {r.error}", file=sys.stderr)
            continue
        if args.save_json_dir:
            args.save_json_dir.mkdir(parents=True, exist_ok=True)
            out_json = args.save_json_dir / f"{r.match_id}.json"
            out_json.write_text(json.dumps(r.payload, indent=2), encoding="utf-8")
        try:
            rows.append(match_payload_to_row(r.payload))
        except Exception as e:  # noqa: BLE001 — surface parse issues per match
            errors += 1
            print(f"[skip] {r.match_id}: parse error: {e}", file=sys.stderr)

    if not rows:
        raise SystemExit("No rows produced. Fix match ids / region / API key and retry.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Wrote {len(rows)} rows to {args.out} ({errors} skipped)")


if __name__ == "__main__":
    main()
