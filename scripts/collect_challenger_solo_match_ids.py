#!/usr/bin/env python3
"""
Collect many ranked-solo match ids from *current Challenger ladder* players on a platform.

This samples high-MMR ranked solo from current Challenger ladder entrants: every sampled
player is Challenger, and we only pull
queue-filtered match ids (default queue 420 = Ranked Solo).

Notes:
  - Uses League v4 on the *platform* host (e.g. na1.api.riotgames.com), then Match v5 on the
    *regional* routing host (e.g. americas.api.riotgames.com).
  - Respects dev key rate limits via --sleep between calls.

Example (NA Challenger → solo ranked match ids):
  export RIOT_API_KEY="..."
  python scripts/collect_challenger_solo_match_ids.py --platform na1 --players 40 --target 400 \\
      --out data/raw/match_ids_challenger_na1.txt

Then:
  python scripts/riot_matches_to_csv.py --region americas --match-ids-file data/raw/match_ids_challenger_na1.txt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.riot_http import riot_get_json
from retep.riot_platform import routing_for_platform


def _entry_puuid(entry: dict, platform: str, token: str) -> str | None:
    pu = entry.get("puuid")
    if isinstance(pu, str) and len(pu) > 10:
        return pu
    sid = entry.get("summonerId")
    if not isinstance(sid, str) or not sid:
        return None
    url = f"https://{platform}.api.riotgames.com/lol/summoner/v4/summoners/{sid}"
    try:
        s = riot_get_json(url, token)
    except requests.HTTPError:
        return None
    p2 = s.get("puuid")
    return str(p2) if p2 else None


def _match_id_pages(
    routing: str,
    puuid: str,
    token: str,
    *,
    queue: int,
    max_ids: int,
    sleep_s: float,
) -> list[str]:
    """Paged /lol/match/v5/matches/by-puuid/{puuid}/ids (max 100 per call)."""
    out: list[str] = []
    start = 0
    q = quote(puuid, safe="")
    while len(out) < max_ids:
        if start and sleep_s > 0:
            time.sleep(sleep_s)
        take = min(100, max_ids - len(out))
        url = (
            f"https://{routing}.api.riotgames.com/lol/match/v5/matches/by-puuid/{q}/ids"
            f"?start={start}&count={take}&queue={queue}"
        )
        batch = riot_get_json(url, token)
        if not isinstance(batch, list) or not batch:
            break
        out.extend(str(x) for x in batch)
        start += len(batch)
        if len(batch) < take:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="na1", help="LoL platform routing, e.g. na1, kr, euw1")
    ap.add_argument(
        "--players",
        type=int,
        default=40,
        help="How many Challenger ladder entries (from the top of the list) to sample",
    )
    ap.add_argument(
        "--per-player",
        type=int,
        default=80,
        help="Max match ids to try to collect per sampled player (paged in chunks of 100)",
    )
    ap.add_argument(
        "--target",
        type=int,
        default=400,
        help="Stop once we have this many unique match ids (or run out)",
    )
    ap.add_argument(
        "--queue",
        type=int,
        default=420,
        help="Riot queue id (420 = Ranked Solo/Duo). See Riot queue constants.",
    )
    ap.add_argument("--sleep", type=float, default=1.2, help="Sleep seconds between API calls")
    ap.add_argument("--out", type=Path, default=Path("data/raw/match_ids_challenger.txt"))
    args = ap.parse_args()

    token = os.environ.get("RIOT_API_KEY", "").strip()
    if not token:
        raise SystemExit("Set RIOT_API_KEY in your environment.")

    platform = args.platform.strip().lower()
    routing = routing_for_platform(platform)

    league_url = (
        f"https://{platform}.api.riotgames.com/lol/league/v4/challengerleagues/by-queue/"
        "RANKED_SOLO_5x5"
    )
    try:
        league = riot_get_json(league_url, token)
    except requests.HTTPError as e:
        body = (e.response.text if e.response is not None else "")[:800]
        raise SystemExit(f"Challenger league fetch failed: HTTP {e.response.status_code if e.response else '?'}: {body}") from e

    entries = list(league.get("entries") or [])
    entries.sort(key=lambda e: int(e.get("leaguePoints") or 0), reverse=True)
    slice_e = entries[: max(1, args.players)]

    seen: set[str] = set()
    ordered: list[str] = []

    for i, ent in enumerate(slice_e):
        if len(ordered) >= args.target:
            break
        if args.sleep > 0 and i:
            time.sleep(args.sleep)
        puuid = _entry_puuid(ent, platform, token)
        if not puuid:
            print(f"[skip] no puuid for entry {ent.get('summonerName')!r}", file=sys.stderr)
            continue
        mids = _match_id_pages(
            routing,
            puuid,
            token,
            queue=args.queue,
            max_ids=args.per_player,
            sleep_s=args.sleep,
        )
        for mid in mids:
            if mid not in seen:
                seen.add(mid)
                ordered.append(mid)
            if len(ordered) >= args.target:
                break

    if not ordered:
        raise SystemExit("No match ids collected (summoner-v4 deprecated? wrong platform?).")

    header = [
        "# Unique match ids from Challenger ladder players (queue-filtered).",
        f"# platform={platform} routing={routing} queue={args.queue} players_scanned={len(slice_e)}",
    ]
    text = "\n".join(header) + "\n" + "\n".join(ordered) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote {len(ordered)} unique ids to {args.out}")


if __name__ == "__main__":
    main()
