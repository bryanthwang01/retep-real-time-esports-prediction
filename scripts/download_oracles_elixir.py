#!/usr/bin/env python3
"""
Oracle's Elixir "automatic download" helper.

The official site often serves downloads via a JS app, so this repo cannot reliably
scrape fresh CSV links from HTML. What *does* work well:

  1) In your browser, open DevTools → Network → filter "csv"
  2) Click the real download button on Oracle's Elixir (or any host)
  3) Copy the request URL(s) into data/raw/oracle_urls.txt (one per line)
  4) Run:
       python scripts/download_oracles_elixir.py

This is a thin wrapper around scripts/download_urls.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--urls-file",
        type=Path,
        default=Path("data/raw/oracle_urls.txt"),
        help="Text file with one direct download URL per line",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/oracles_elixir"),
    )
    args = ap.parse_args()

    if not args.urls_file.exists():
        raise SystemExit(
            f"Missing {args.urls_file}.\n"
            "Copy data/raw/oracle_urls.example.txt → data/raw/oracle_urls.txt and paste real CSV URLs."
        )

    script = Path(__file__).resolve().parent / "download_urls.py"
    cmd = [
        sys.executable,
        str(script),
        "--urls-file",
        str(args.urls_file),
        "--out-dir",
        str(args.out_dir),
    ]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
