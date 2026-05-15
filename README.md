# RETEP: REal-Time Esports Prediction

RETEP predicts the eventual winner of a League of Legends match from visible game state. The tabular Riot API and temporal baselines live in `retep/` and `scripts/`; the OCR branch converts broadcast screenshots or sampled video frames into the same kind of structured numeric features.

## OCR Dependencies

Install Python dependencies:

```bash
pip install -r requirements.txt
```

The default OCR backend uses `pytesseract`, which also needs the system Tesseract executable:

- Windows: install Tesseract from the UB Mannheim build and add `tesseract.exe` to `PATH`.
- macOS: `brew install tesseract`
- Ubuntu/Debian: `sudo apt-get install tesseract-ocr`

`easyocr` is optionally supported with `--backend easyocr` if you install it separately.

## Run OCR On A Folder

```bash
python scripts/run_ocr.py \
  --input_dir data/screenshots \
  --output data/interim/ocr_features.csv \
  --regions configs/ocr_regions_default.json \
  --backend tesseract
```

The script recursively processes `.png`, `.jpg`, `.jpeg`, and `.webp` files. Output can be `.csv`, `.json`, `.jsonl`, or `.parquet`.

Important output columns include `image_path`, `match_id`, `frame_time_seconds`, `game_clock_seconds`, `blue_team_kills`, `red_team_kills`, `blue_gold`, `red_gold`, objective/tower counts, per-field confidence columns, `raw_<region>` debug text, `parse_status`, and `error`.

## Tune Regions

Edit `configs/ocr_regions_default.json`. Region coordinates are normalized fractions of image width/height:

```json
"game_clock": {"x1": 0.483, "y1": 0.047, "x2": 0.517, "y2": 0.075}
```

This makes the same config scale across 720p, 1080p, and similar 16:9 captures, but broadcast overlays vary. Start by tuning `game_clock` and `score_kills`, then add gold/objective regions.

Save debug crops while tuning:

```bash
python scripts/run_ocr.py \
  --input_dir data/screenshots \
  --output data/interim/ocr_features.csv \
  --save_debug_crops data/interim/debug_ocr_crops
```

Each image gets raw and preprocessed crops per region.

## Evaluate OCR

Create a small manual label CSV with `image_path` and any fields you want to check, for example:

```csv
image_path,game_clock_seconds,blue_team_kills,red_team_kills,blue_gold,red_gold
frame_001.png,754,5,8,12300,14100
```

Then run:

```bash
python scripts/evaluate_ocr.py \
  --pred data/interim/ocr_features.csv \
  --labels data/ocr_labels.csv
```

The evaluator reports exact match accuracy, mean absolute error, parse failure rate, and worst failures for numeric fields.

## ML Integration

OCR output is intentionally tabular. Use the parsed columns directly for analysis, or convert them into temporal-style features with `retep.vision.feature_adapter.ocr_rows_to_temporal_features`. You still need labels such as `blue_win` or `result` before using the existing training scripts.

## Limitations

- Broadcast HUD layouts vary by league, year, replay mode, and resolution, so ROI tuning is manual.
- Tiny icon counts and stylized gold text may need per-region preprocessing changes.
- OCR rows from pro broadcasts will not exactly match the high-Elo ranked Riot API distribution.
- This is a modular OCR MVP, not a trained object detector or custom OCR model.
