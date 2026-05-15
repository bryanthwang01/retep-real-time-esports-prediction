#!/usr/bin/env python3
"""
Download CSV (or any) files from a list of URLs.

Oracle's Elixir moved many downloads behind JS; this script expects *direct* URLs.
How to collect URLs quickly:
  - Chrome: DevTools → Network → filter "csv" → click site download → copy request URL
  - Paste one URL per line into a text file and run:
      python scripts/download_urls.py --urls-file data/raw/my_urls.txt --out-dir data/raw/oe
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retep.http_download import download_url


def _read_urls(path: Path) -> list[str]:
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("http://") or s.lower().startswith("https://"):
            out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls-file", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw/oracles_elixir"))
    ap.add_argument("--sleep", type=float, default=0.35)
    args = ap.parse_args()

    urls = _read_urls(args.urls_file)
    if not urls:
        raise SystemExit(f"No URLs in {args.urls_file}")

    ok = 0
    for i, url in enumerate(urls):
        if i and args.sleep > 0:
            time.sleep(args.sleep)
        try:
            dest = download_url(url, args.out_dir)
            print(f"OK {dest}")
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {url}\n  {e}", file=sys.stderr)
    print(f"Done: {ok}/{len(urls)} saved under {args.out_dir}")


if __name__ == "__main__":
    main()
