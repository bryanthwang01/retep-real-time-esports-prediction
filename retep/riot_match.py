from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from retep.riot_http import riot_headers


@dataclass(frozen=True)
class FetchResult:
    match_id: str
    payload: dict[str, Any] | None
    error: str | None


def fetch_match_v5(match_id: str, *, region: str, api_key: str, timeout: int = 45) -> dict[str, Any]:
    url = f"https://{region}.api.riotgames.com/lol/match/v5/matches/{match_id}"
    req = Request(url, headers=riot_headers(api_key))
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_match_safe(match_id: str, *, region: str, api_key: str) -> FetchResult:
    try:
        payload = fetch_match_v5(match_id, region=region, api_key=api_key)
        return FetchResult(match_id=match_id, payload=payload, error=None)
    except HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:800]
        return FetchResult(match_id=match_id, payload=None, error=f"HTTP {e.code}: {body}")
    except URLError as e:
        return FetchResult(match_id=match_id, payload=None, error=f"URLError: {e}")


def _sum_team(participants: list[dict[str, Any]], team_id: int, key: str) -> float:
    total = 0.0
    for p in participants:
        if p.get("teamId") != team_id:
            continue
        v = p.get(key, 0) or 0
        try:
            total += float(v)
        except (TypeError, ValueError):
            continue
    return total


def _team_win(participants: list[dict[str, Any]], team_id: int) -> int:
    for p in participants:
        if p.get("teamId") != team_id:
            continue
        return 1 if p.get("win") else 0
    raise ValueError(f"No participants for teamId={team_id}")


def match_payload_to_row(payload: dict[str, Any]) -> dict[str, Any]:
    """
    One row per match, blue side = teamId 100, red = 200 (Summoner's Rift convention).
    """
    meta = payload.get("metadata") or {}
    info = payload.get("info") or {}
    parts: list[dict[str, Any]] = list(info.get("participants") or [])
    if len(parts) != 10:
        raise ValueError(f"Expected 10 participants, got {len(parts)}")

    game_creation_ms = int(info.get("gameCreation") or 0)
    dt = datetime.fromtimestamp(game_creation_ms / 1000.0, tz=timezone.utc)

    duration = info.get("gameDuration")
    try:
        duration_sec = int(float(duration)) if duration is not None else 0
    except (TypeError, ValueError):
        duration_sec = 0

    blue_win = _team_win(parts, 100)

    row: dict[str, Any] = {
        "gameid": str(meta.get("matchId") or info.get("gameId") or ""),
        "date": dt.date().isoformat(),
        "game_ts_utc": dt.isoformat(),
        "queue_id": int(info.get("queueId") or 0),
        "patch": str(info.get("gameVersion") or ""),
        "duration_sec": duration_sec,
        "blue_win": int(blue_win),
        "blue_kills": int(_sum_team(parts, 100, "kills")),
        "red_kills": int(_sum_team(parts, 200, "kills")),
        "blue_deaths": int(_sum_team(parts, 100, "deaths")),
        "red_deaths": int(_sum_team(parts, 200, "deaths")),
        "blue_assists": int(_sum_team(parts, 100, "assists")),
        "red_assists": int(_sum_team(parts, 200, "assists")),
        "blue_gold": int(_sum_team(parts, 100, "goldEarned")),
        "red_gold": int(_sum_team(parts, 200, "goldEarned")),
        "blue_damage": int(_sum_team(parts, 100, "totalDamageDealtToChampions")),
        "red_damage": int(_sum_team(parts, 200, "totalDamageDealtToChampions")),
        "blue_vision": int(_sum_team(parts, 100, "visionScore")),
        "red_vision": int(_sum_team(parts, 200, "visionScore")),
        "blue_cs": int(_sum_team(parts, 100, "totalMinionsKilled")),
        "red_cs": int(_sum_team(parts, 200, "totalMinionsKilled")),
    }
    return row


def require_api_key() -> str:
    key = os.environ.get("RIOT_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set RIOT_API_KEY in your environment.")
    return key


def fetch_many_with_sleep(
    match_ids: list[str],
    *,
    region: str,
    sleep_s: float,
) -> list[FetchResult]:
    key = require_api_key()
    out: list[FetchResult] = []
    for i, mid in enumerate(match_ids):
        if i > 0 and sleep_s > 0:
            time.sleep(sleep_s)
        out.append(fetch_match_safe(mid.strip(), region=region, api_key=key))
    return out
