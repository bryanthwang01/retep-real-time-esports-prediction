from __future__ import annotations

import pandas as pd


def ocr_rows_to_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert OCR output rows into numeric columns close to the per-minute model schema.

    This is an adapter, not a full training join. Labels such as blue_win/result still
    need to come from manual labels or match metadata before using train_baseline.py.
    """
    out = pd.DataFrame()
    out["gameid"] = df.get("match_id")
    out["time_sec"] = pd.to_numeric(df.get("game_clock_seconds"), errors="coerce")
    out["minute"] = (out["time_sec"] / 60.0).round(2)

    for col in [
        "blue_team_kills",
        "red_team_kills",
        "blue_gold",
        "red_gold",
        "blue_towers",
        "red_towers",
        "blue_dragons",
        "red_dragons",
    ]:
        out[col] = pd.to_numeric(df.get(col), errors="coerce")

    out["kill_diff"] = out["blue_team_kills"] - out["red_team_kills"]
    out["gold_diff"] = out["blue_gold"] - out["red_gold"]
    out["tower_diff"] = out["blue_towers"] - out["red_towers"]
    out["dragon_diff"] = out["blue_dragons"] - out["red_dragons"]
    return out
