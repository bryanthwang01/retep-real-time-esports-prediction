#!/usr/bin/env python3
"""Run ROI-based HUD OCR on one screenshot.

For folder-scale OCR, use scripts/run_ocr.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--rois", type=Path, default=Path("configs/ocr_regions_default.json"))
    ap.add_argument("--json", action="store_true", help="Print JSON to stdout")
    args = ap.parse_args()

    try:
        from retep.vision.hud_ocr import extract_scoreboard_fields
    except ImportError as e:
        raise SystemExit(
            "Missing OCR dependency. Run `pip install -r requirements.txt` before OCR extraction."
        ) from e

    fields = extract_scoreboard_fields(args.image, args.rois)
    if args.json:
        print(json.dumps(fields, ensure_ascii=False, indent=2))
    else:
        for k, v in fields.items():
            print(f"{k}: {v!r}")


if __name__ == "__main__":
    main()
