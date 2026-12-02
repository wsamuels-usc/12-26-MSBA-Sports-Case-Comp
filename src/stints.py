"""Phase 2b: stints = continuous stretches with the same 10 players on the floor.

A new stint starts whenever the set of 10 player ids changes (slot order is ignored). Rows with an incomplete lineup
are zero-duration in-between states and are skipped. Free-throw rows that carry the at-foul lineup after a
substitution form their own zero-duration stints, so their points go to the lineup on the floor at the foul.

Possessions are credited to the stint containing the row that ends them, matching ``src/possessions.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AWAY_IDS = [f"away_{i}" for i in range(1, 6)]
HOME_IDS = [f"home_{i}" for i in range(1, 6)]


def build_stints(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per stint: game, period, start/end second, duration, both fives (sorted ids), points and possessions.

    ``ev`` must carry ``poss_id`` and ``offense`` (``possessions.tag_possessions``).
    """
    e = ev.copy()
    # The ending row of each possession decides which stint gets the possession.
    is_end = e["poss_id"].ne(e.groupby("game_id")["poss_id"].shift(-1))
    ok = e["lineup_ok"].values
    away = np.sort(e.loc[ok, AWAY_IDS].values.astype(str), axis=1)
    home = np.sort(e.loc[ok, HOME_IDS].values.astype(str), axis=1)
    key = pd.Series(None, index=e.index, dtype="object")
    key[ok] = ["|".join(a) + "#" + "|".join(h) for a, h in zip(away, home)]
    # Incomplete-lineup rows (zero duration) stay with the stint before them, so their points are not lost.
    key = key.groupby([e["game_id"], e["period"]]).ffill().groupby([e["game_id"], e["period"]]).bfill()
    new = key.ne(key.shift()) | e["game_id"].ne(e["game_id"].shift()) | e["period"].ne(e["period"].shift())
    e["stint_id"] = new.cumsum().values
    e.loc[~e["lineup_ok"], AWAY_IDS + HOME_IDS] = None

    e["away_poss"] = is_end & e["offense"].eq(e["away_team"])
    e["home_poss"] = is_end & e["offense"].eq(e["home_team"])
    e["away_pts"] = e["points"].where(e["team"].eq(e["away_team"]), 0)
    e["home_pts"] = e["points"].where(e["team"].eq(e["home_team"]), 0)

    g = e.groupby("stint_id")
    s = g.agg(game_id=("game_id", "first"), season=("season", "first"), phase=("phase", "first"),
              period=("period", "first"), away_team=("away_team", "first"), home_team=("home_team", "first"),
              seconds=("play_len_s", "sum"), away_pts=("away_pts", "sum"), home_pts=("home_pts", "sum"),
              away_poss=("away_poss", "sum"), home_poss=("home_poss", "sum"))
    s["start_s"] = g["game_s"].first() - g["play_len_s"].first()
    s["end_s"] = g["game_s"].last()
    first_rows = e[e["lineup_ok"]].groupby("stint_id").head(1).set_index("stint_id").reindex(s.index)
    s[[f"away_p{i}" for i in range(1, 6)]] = np.sort(first_rows[AWAY_IDS].values.astype(str), axis=1)
    s[[f"home_p{i}" for i in range(1, 6)]] = np.sort(first_rows[HOME_IDS].values.astype(str), axis=1)
    return s.reset_index()
