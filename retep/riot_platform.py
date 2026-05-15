"""Map LoL *platform* hosts (na1, kr, …) to match-v5 *regional* routing (americas, asia, europe)."""

from __future__ import annotations

_PLATFORM_TO_ROUTING: dict[str, str] = {
    "br1": "americas",
    "la1": "americas",
    "la2": "americas",
    "na1": "americas",
    "oc1": "americas",
    "jp1": "asia",
    "kr": "asia",
    "me1": "europe",
    "eun1": "europe",
    "euw1": "europe",
    "tr1": "europe",
    "ru": "europe",
}


def routing_for_platform(platform: str) -> str:
    p = platform.strip().lower()
    try:
        return _PLATFORM_TO_ROUTING[p]
    except KeyError as e:
        raise ValueError(
            f"Unknown platform {platform!r}. Known: {sorted(_PLATFORM_TO_ROUTING)}"
        ) from e
