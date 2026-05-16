# OCR Validation Summary

## Pipeline

The OCR pipeline converts League of Legends broadcast screenshots or sampled frames into structured scoreboard features. It uses normalized regions of interest, per-region preprocessing, OCR backends, parsers, and a postprocessing layer that adds cleaned values, missingness indicators, quality flags, and static model features.

## Validation Set

Current validation uses 20 manually labeled screenshots from the same or similar broadcast layout.

Latest field-level results:

- `game_clock_seconds`: exact=0.900, parse_failure=0.100
- `blue_team_kills`: exact=0.600, parse_failure=0.350
- `red_team_kills`: exact=0.500, parse_failure=0.350
- `blue_gold`: exact=0.650, parse_failure=0.200
- `red_gold`: exact=0.800, parse_failure=0.050

## Findings

- Clock and gold became reasonably reliable after ROI tuning.
- Kill extraction remains noisier because the visible digits are tiny and close to scoreboard icons.
- Postprocessing catches obvious early-game gold decimal-loss errors and implausible early kill readings.

## Limitations

- The validation set is small.
- Results are tied to the current broadcast layout.
- New overlays will need manual ROI tuning.
- OCR-derived features are noisier than Riot API features.

## Project Fit

The API/timeline branch supports scalable modeling on structured Riot data. The OCR branch supports the original screenshot-based visible-HUD prediction plan by producing tabular features from frames. The final project can compare static OCR-derived features with API-derived match/timeline features.
