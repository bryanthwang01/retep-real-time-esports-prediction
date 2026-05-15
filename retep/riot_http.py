"""Shared HTTP headers for Riot API (avoid Cloudflare 403 / error 1010 on bare urllib)."""

from __future__ import annotations

import requests


def riot_headers(api_key: str) -> dict[str, str]:
    return {
        "X-Riot-Token": api_key.strip(),
        # Riot/Cloudflare often blocks Python's default urllib UA; keep this descriptive.
        "User-Agent": "RETEP/0.1 (student project; Python requests)",
        "Accept": "application/json",
    }


def riot_get_json(url: str, api_key: str, *, timeout: int = 60):
    r = requests.get(url, headers=riot_headers(api_key), timeout=timeout)
    r.raise_for_status()
    return r.json()
