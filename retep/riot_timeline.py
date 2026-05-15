from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

from retep.riot_http import riot_headers


def require_api_key() -> str:
    key = os.environ.get("RIOT_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set RIOT_API_KEY in your environment.")
    return key


def fetch_timeline_v5(match_id: str, *, region: str, api_key: str, timeout: int = 60) -> dict[str, Any]:
    url = f"https://{region}.api.riotgames.com/lol/match/v5/matches/{match_id}/timeline"
    r = requests.get(url, headers=riot_headers(api_key), timeout=timeout)
    r.raise_for_status()
    return r.json()


def participant_team_map(match_payload: dict[str, Any]) -> dict[int, int]:
    """participantId -> teamId (100 blue, 200 red)."""
    parts = (match_payload.get("info") or {}).get("participants") or []
    out: dict[int, int] = {}
    for p in parts:
        pid = int(p.get("participantId") or 0)
        tid = int(p.get("teamId") or 0)
        if pid and tid in (100, 200):
            out[pid] = tid
    if len(out) != 10:
        raise ValueError(f"Expected 10 participant ids with teamId; got {len(out)}")
    return out


def blue_win_from_match(match_payload: dict[str, Any]) -> int:
    parts = (match_payload.get("info") or {}).get("participants") or []
    for p in parts:
        if int(p.get("teamId") or 0) == 100:
            return 1 if p.get("win") else 0
    raise ValueError("Could not resolve blue side win")


def match_date_str(match_payload: dict[str, Any]) -> str:
    info = match_payload.get("info") or {}
    ms = int(info.get("gameCreation") or 0)
    dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    return dt.date().isoformat()


def timeline_to_per_minute_rows(
    match_payload: dict[str, Any],
    timeline_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    meta = match_payload.get("metadata") or {}
    gameid = str(meta.get("matchId") or "")
    pid_to_team = participant_team_map(match_payload)
    y = int(blue_win_from_match(match_payload))
    date = match_date_str(match_payload)

    frames = (timeline_payload.get("info") or {}).get("frames") or []
    rows: list[dict[str, Any]] = []

    for fr in frames:
        ts_ms = int(fr.get("timestamp") or 0)
        t_min = ts_ms / 60000.0
        pfs = fr.get("participantFrames") or {}
        blue_gold = red_gold = blue_cs = red_cs = blue_xp = red_xp = 0.0
        for k, pf in pfs.items():
            try:
                pid = int(k)
            except ValueError:
                continue
            team = pid_to_team.get(pid)
            if team not in (100, 200):
                continue
            gold = float(pf.get("totalGold") or 0)
            cs = float(pf.get("minionsKilled") or 0) + float(pf.get("jungleMinionsKilled") or 0)
            xp = float(pf.get("xp") or 0)
            if team == 100:
                blue_gold += gold
                blue_cs += cs
                blue_xp += xp
            else:
                red_gold += gold
                red_cs += cs
                red_xp += xp

        rows.append(
            {
                "gameid": gameid,
                "date": date,
                "minute": float(t_min),
                "blue_gold": int(blue_gold),
                "red_gold": int(red_gold),
                "gold_diff": int(blue_gold - red_gold),
                "blue_cs": int(blue_cs),
                "red_cs": int(red_cs),
                "cs_diff": int(blue_cs - red_cs),
                "blue_xp": int(blue_xp),
                "red_xp": int(red_xp),
                "xp_diff": int(blue_xp - red_xp),
                "blue_win": y,
            }
        )
    return rows


def fetch_match_v5_requests(match_id: str, *, region: str, api_key: str) -> dict[str, Any]:
    url = f"https://{region}.api.riotgames.com/lol/match/v5/matches/{match_id}"
    r = requests.get(url, headers=riot_headers(api_key), timeout=60)
    r.raise_for_status()
    return r.json()


def collect_timeline_dataset(
    match_ids: list[str],
    *,
    region: str,
    sleep_s: float,
) -> pd.DataFrame:
    key = require_api_key()
    all_rows: list[dict[str, Any]] = []
    for i, mid in enumerate(match_ids):
        if i and sleep_s > 0:
            time.sleep(sleep_s)
        try:
            m = fetch_match_v5_requests(mid, region=region, api_key=key)
            tl = fetch_timeline_v5(mid, region=region, api_key=key)
            all_rows.extend(timeline_to_per_minute_rows(m, tl))
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {mid}: {e}", file=sys.stderr)
    if not all_rows:
        raise SystemExit("No timeline rows produced.")
    return pd.DataFrame(all_rows)
