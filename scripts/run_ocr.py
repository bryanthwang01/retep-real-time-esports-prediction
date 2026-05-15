#!/usr/bin/env python3
"""Batch OCR extraction for League HUD screenshots or sampled video frames."""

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
    ap.add_argument("--input_dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--regions", type=Path, default=Path("configs/ocr_regions_default.json"))
    ap.add_argument("--backend", choices=["tesseract", "easyocr"], default="tesseract")
    ap.add_argument("--save_debug_crops", type=Path, default=None)
    args = ap.parse_args()

    try:
        from retep.vision.backends import create_backend
        from retep.vision.extract import extract_image, iter_images
        from retep.vision.regions import load_region_config
    except ImportError as e:
        raise SystemExit(
            "Missing OCR dependency. Run `pip install -r requirements.txt` and ensure "
            "OpenCV is installed for image loading/preprocessing."
        ) from e

    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    try:
        regions = load_region_config(args.regions)
        backend = create_backend(args.backend)
    except Exception as e:
        raise SystemExit(f"Could not initialize OCR pipeline: {e}") from e

    image_paths = list(iter_images(args.input_dir))
    print(f"Found {len(image_paths)} image(s) under {args.input_dir}")

    rows: list[dict[str, object]] = []
    for i, image_path in enumerate(image_paths, start=1):
        print(f"[{i}/{len(image_paths)}] {image_path}")
        rows.append(
            extract_image(
                image_path,
                regions,
                backend=backend,
                save_debug_crops=args.save_debug_crops,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_rows(rows, args.output)
    print(f"Wrote {len(rows)} row(s) to {args.output}")


def _write_rows(rows: list[dict[str, object]], output: Path) -> None:
    import pandas as pd

    suffix = output.suffix.lower()
    df = pd.DataFrame(rows)
    if suffix == ".parquet":
        df.to_parquet(output, index=False)
    elif suffix == ".jsonl":
        with output.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif suffix == ".json":
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        df.to_csv(output, index=False)


if __name__ == "__main__":
    main()
