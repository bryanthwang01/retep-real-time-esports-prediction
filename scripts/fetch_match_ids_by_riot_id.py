#!/usr/bin/env python3
"""
Fetch recent match-v5 ids for your Riot ID (gameName + tagLine) using official APIs.

1) export RIOT_API_KEY="RGAPI-..."
2) python scripts/fetch_match_ids_by_riot_id.py --region americas --riot-id "Name#NA1" --out data/raw/match_ids.txt

Routing region (same as other scripts): americas | asia | europe
Docs:
  https://developer.riotgames.com/apis#account-v1/GET_getByRiotId
  https://developer.riotgames.com/apis#match-v5/GET_getMatchIdsByPuuid
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from urllib.parse import quote

import requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.riot_http import riot_get_json


def parse_riot_id(riot_id: str) -> tuple[str, str]:
    s = riot_id.strip()
    if "#" not in s:
        raise ValueError('Use format "GameName#TAG" (example: Summoner#NA1)')
    name, tag = s.rsplit("#", 1)
    name, tag = name.strip(), tag.strip()
    if not name or not tag:
        raise ValueError("Empty game name or tag after split.")
    return name, tag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="asia", help="Routing cluster: americas | asia | europe")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--riot-id", type=str, help='Combined id like "Name#NA1"')
    g.add_argument("--game-name", type=str, help="Riot gameName (use with --tag-line)")
    ap.add_argument("--tag-line", type=str, default=None)
    ap.add_argument("--count", type=int, default=20, help="How many match ids to request (max 100)")
    ap.add_argument(
        "--queue",
        type=int,
        default=None,
        help="Optional Riot queue filter (e.g. 420 = Ranked Solo/Duo). Omit for all queues.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write ids one per line (with a short header). Default: print to stdout",
    )
    args = ap.parse_args()

    token = os.environ.get("RIOT_API_KEY", "").strip()
    if not token:
        raise SystemExit("Set RIOT_API_KEY in your environment.")

    if args.riot_id:
        game_name, tag_line = parse_riot_id(args.riot_id)
    else:
        if not args.tag_line:
            raise SystemExit("--game-name requires --tag-line")
        game_name, tag_line = args.game_name.strip(), args.tag_line.strip()

    q_name = quote(game_name, safe="")
    q_tag = quote(tag_line, safe="")
    base = f"https://{args.region}.api.riotgames.com"

    acc_url = f"{base}/riot/account/v1/accounts/by-riot-id/{q_name}/{q_tag}"
    try:
        acc = riot_get_json(acc_url, token)
    except requests.HTTPError as e:
        body = (e.response.text if e.response is not None else "")[:800]
        hint = ""
        if e.response is not None and e.response.status_code == 403 and "1010" in body:
            hint = (
                "\nHint: Cloudflare blocked the request. Retry after `pip install -U requests certifi`, "
                "disable VPN/proxy, or regenerate your dev API key."
            )
        raise SystemExit(f"Account lookup failed HTTP {e.response.status_code if e.response else '?'}: {body}{hint}") from e
    except requests.RequestException as e:
        raise SystemExit(f"Network error: {e}") from e

    puuid = str(acc.get("puuid") or "")
    if not puuid:
        raise SystemExit(f"Unexpected account response: {acc}")

    n = max(1, min(int(args.count), 100))
    ids_url = f"{base}/lol/match/v5/matches/by-puuid/{quote(puuid, safe='')}/ids?start=0&count={n}"
    if args.queue is not None:
        ids_url += f"&queue={int(args.queue)}"
    try:
        ids = riot_get_json(ids_url, token)
    except requests.HTTPError as e:
        body = (e.response.text if e.response is not None else "")[:800]
        raise SystemExit(f"Match list failed HTTP {e.response.status_code if e.response else '?'}: {body}") from e

    if not isinstance(ids, list) or not ids:
        raise SystemExit("No match ids returned (new account / no ranked history / wrong region?).")

    lines = [
        "# Auto-generated match ids (Riot official API). Lines starting with # are ignored by collectors.",
        f"# riot_id={game_name}#{tag_line} region={args.region} queue={args.queue if args.queue is not None else 'all'}",
        *[str(x) for x in ids],
    ]
    text = "\n".join(lines) + "\n"

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {len(ids)} ids to {args.out}")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
