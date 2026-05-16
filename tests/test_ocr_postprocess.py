from __future__ import annotations

import numpy as np
import pandas as pd

from retep.vision.postprocess import apply_temporal_consistency, postprocess_ocr_dataframe


def test_early_game_gold_decimal_loss_correction() -> None:
    out = postprocess_ocr_dataframe(pd.DataFrame([{"game_clock_seconds": 133, "blue_gold": 43000}]))
    assert out.loc[0, "blue_gold_clean"] == 4300
    assert "blue_gold_early_gold_scaled_down" in out.loc[0, "ocr_flags"]


def test_late_game_gold_not_scaled() -> None:
    out = postprocess_ocr_dataframe(pd.DataFrame([{"game_clock_seconds": 1471, "red_gold": 44600}]))
    assert out.loc[0, "red_gold_clean"] == 44600


def test_implausible_early_kill_is_nan() -> None:
    out = postprocess_ocr_dataframe(pd.DataFrame([{"game_clock_seconds": 600, "red_team_kills": 23}]))
    assert np.isnan(out.loc[0, "red_team_kills_clean"])
    assert "red_team_kills_early_kill_implausible" in out.loc[0, "ocr_flags"]


def test_normal_late_kill_preserved() -> None:
    out = postprocess_ocr_dataframe(pd.DataFrame([{"game_clock_seconds": 1471, "red_team_kills": 6}]))
    assert out.loc[0, "red_team_kills_clean"] == 6


def test_derived_diffs() -> None:
    row = {
        "game_clock_seconds": 120,
        "blue_gold": 3800,
        "red_gold": 4000,
        "blue_team_kills": 0,
        "red_team_kills": 0,
    }
    out = postprocess_ocr_dataframe(pd.DataFrame([row]))
    assert out.loc[0, "gold_diff_clean"] == -200
    assert out.loc[0, "kill_diff_clean"] == 0


def test_missingness_indicators() -> None:
    out = postprocess_ocr_dataframe(pd.DataFrame([{"game_clock_seconds": 120, "red_gold": 4000}]))
    assert out.loc[0, "blue_gold_missing"] == 1
    assert out.loc[0, "red_gold_missing"] == 0
    assert out.loc[0, "blue_kills_missing"] == 1
    assert out.loc[0, "red_kills_missing"] == 1


def test_quality_score_is_clamped() -> None:
    out = postprocess_ocr_dataframe(
        pd.DataFrame(
            [
                {
                    "game_clock_seconds": 999999,
                    "blue_gold": 999999,
                    "red_gold": None,
                    "blue_team_kills": 999,
                    "red_team_kills": None,
                }
            ]
        )
    )
    assert 0 <= out.loc[0, "ocr_quality_score"] <= 1


def test_temporal_gold_drop_is_flagged() -> None:
    df = pd.DataFrame(
        {
            "game_clock_seconds_clean": [500, 624, 700],
            "red_gold_clean": [17000, 7700, 18300],
            "blue_gold_clean": [16000, 17000, 18000],
            "blue_team_kills_clean": [1, 1, 2],
            "red_team_kills_clean": [2, 2, 2],
            "ocr_flags": ["", "", ""],
        }
    )
    out = apply_temporal_consistency(df)
    assert np.isnan(out.loc[1, "red_gold_clean"])
    assert "red_gold_temporal_drop" in out.loc[1, "ocr_flags"]


def test_temporal_kill_spike_is_flagged() -> None:
    df = pd.DataFrame(
        {
            "game_clock_seconds_clean": [700, 800, 850],
            "blue_gold_clean": [15000, 16000, 17000],
            "red_gold_clean": [15000, 16000, 17000],
            "blue_team_kills_clean": [1, 2, 2],
            "red_team_kills_clean": [2, 23, 2],
            "ocr_flags": ["", "", ""],
        }
    )
    out = apply_temporal_consistency(df)
    assert np.isnan(out.loc[1, "red_team_kills_clean"])
    assert "red_team_kills_temporal_spike" in out.loc[1, "ocr_flags"]


def test_temporal_normal_monotonic_values_preserved() -> None:
    df = pd.DataFrame(
        {
            "game_clock_seconds_clean": [500, 600, 700],
            "blue_gold_clean": [16000, 17000, 18000],
            "red_gold_clean": [17000, 17800, 18300],
            "blue_team_kills_clean": [1, 2, 2],
            "red_team_kills_clean": [1, 2, 2],
            "ocr_flags": ["", "", ""],
        }
    )
    out = apply_temporal_consistency(df)
    assert out["red_gold_clean"].tolist() == [17000, 17800, 18300]
    assert out["red_team_kills_clean"].tolist() == [1, 2, 2]
    assert out["ocr_flags"].tolist() == ["", "", ""]


def test_temporal_recomputes_derived_features() -> None:
    df = pd.DataFrame(
        {
            "game_clock_seconds_clean": [500, 624, 700],
            "blue_gold_clean": [16000, 17000, 18000],
            "red_gold_clean": [17000, 7700, 18300],
            "blue_team_kills_clean": [1, 1, 2],
            "red_team_kills_clean": [2, 2, 2],
            "ocr_flags": ["", "", ""],
        }
    )
    out = apply_temporal_consistency(df)
    assert np.isnan(out.loc[1, "gold_diff_clean"])
    assert np.isnan(out.loc[1, "total_gold_clean"])
    assert out.loc[1, "red_gold_missing"] == 1


def test_temporal_quality_score_decreases() -> None:
    df = pd.DataFrame(
        {
            "game_clock_seconds_clean": [700, 800, 850],
            "blue_gold_clean": [15000, 16000, 17000],
            "red_gold_clean": [15000, 16000, 17000],
            "blue_team_kills_clean": [1, 2, 2],
            "red_team_kills_clean": [2, 23, 2],
            "ocr_flags": ["", "", ""],
        }
    )
    before = apply_temporal_consistency(df.iloc[[0, 2]].copy())["ocr_quality_score"].mean()
    out = apply_temporal_consistency(df)
    assert out.loc[1, "ocr_quality_score"] < before


def test_temporal_ignores_rows_with_missing_clock() -> None:
    df = pd.DataFrame(
        {
            "game_clock_seconds_clean": [1000, np.nan, 1100],
            "blue_gold_clean": [40000, 27000, 43000],
            "red_gold_clean": [39000, 40000, 42000],
            "blue_team_kills_clean": [4, 4, 5],
            "red_team_kills_clean": [3, 3, 4],
            "ocr_flags": ["", "game_clock_missing", ""],
        }
    )
    out = apply_temporal_consistency(df)
    assert out.loc[1, "blue_gold_clean"] == 27000
    assert "game_clock_missing" in out.loc[1, "ocr_flags"]
    assert "blue_gold_temporal_drop" not in out.loc[1, "ocr_flags"]


def test_postprocess_preserves_optional_objectives() -> None:
    out = postprocess_ocr_dataframe(
        pd.DataFrame(
            [
                {
                    "game_clock_seconds": 120,
                    "blue_grubs": 3,
                    "red_grubs": 1,
                    "blue_dragons": 1,
                    "red_dragons": 0,
                }
            ]
        )
    )
    assert out.loc[0, "blue_grubs_clean"] == 3
    assert out.loc[0, "red_grubs_clean"] == 1
    assert out.loc[0, "grubs_diff_clean"] == 2
    assert out.loc[0, "blue_dragons_clean"] == 1
    assert out.loc[0, "red_dragons_clean"] == 0
    assert out.loc[0, "dragons_diff_clean"] == 1


def test_missing_objectives_do_not_break_postprocessing() -> None:
    out = postprocess_ocr_dataframe(pd.DataFrame([{"game_clock_seconds": 120}]))
    assert "blue_grubs_clean" in out.columns
    assert "dragons_diff_clean" in out.columns
    assert np.isnan(out.loc[0, "blue_grubs_clean"])
    assert np.isnan(out.loc[0, "dragons_diff_clean"])
