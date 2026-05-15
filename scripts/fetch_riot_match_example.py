#!/usr/bin/env python3
"""
Minimal Riot API example: fetch one match by match id (region routing required).

Setup:
  export RIOT_API_KEY="RGAPI-..."
  python scripts/fetch_riot_match_example.py --region americas --match-id <id>

Docs: https://developer.riotgames.com/apis#match-v5/GET_getMatch
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.riot_http import riot_headers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="americas", help="Riot routing value, e.g. americas, asia, europe")
    ap.add_argument("--match-id", required=True, help="Match id from match-v5")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    key = os.environ.get("RIOT_API_KEY")
    if not key:
        raise SystemExit("Set RIOT_API_KEY in your environment.")

    url = f"https://{args.region}.api.riotgames.com/lol/match/v5/matches/{args.match_id}"
    req = Request(url, headers=riot_headers(key))
    try:
        with urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:500]}") from e
    except URLError as e:
        raise SystemExit(f"Network error: {e}") from e

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(json.dumps({k: payload.get(k) for k in ("metadata", "info")}, indent=2)[:4000])


if __name__ == "__main__":
    main()
