"""Phase 1c: per-game playing time and starter flags, then per player-team-season roles.

Definitions (CLAUDE.md "Core definitions"):
* **Starter (per game)** = in the period-1 "start of period" lineup.
* **Minutes** = sum of ``play_len_s`` over rows where the player is in the row's lineup (backward attribution,
  see ``src/clean.py``). Rows with an incomplete lineup are zero-duration in-between states and are skipped.
* **Bench-eligible (per player-team-season, regular season)** = at least ``BENCH_PCT_MIN`` of games off the bench,
  ``MIN_GP`` games and ``MIN_MPG`` minutes per game, all counted for that team only (traded players get one row per team).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

AWAY_IDS = [f"away_{i}" for i in range(1, 6)]
HOME_IDS = [f"home_{i}" for i in range(1, 6)]


def _on_court_long(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per (event row, player on court) for rows with a full lineup: game_id, team, player_id, seconds."""
    full = ev[ev["lineup_ok"]]
    parts = []
    for cols, team_col in [(AWAY_IDS, "away_team"), (HOME_IDS, "home_team")]:
        for c in cols:
            parts.append(pd.DataFrame({
                "game_id": full["game_id"].values, "team": full[team_col].values,
                "player_id": full[c].values, "seconds": full["play_len_s"].values,
            }))
    return pd.concat(parts, ignore_index=True)


def starters(ev: pd.DataFrame) -> pd.DataFrame:
    """game_id, team, player_id for the five players on each side in each game's period-1 'start of period' row."""
    first = ev[(ev["event_type"] == "start of period") & (ev["period"] == 1)].drop_duplicates("game_id")
    rows = []
    for cols, team_col in [(AWAY_IDS, "away_team"), (HOME_IDS, "home_team")]:
        for c in cols:
            rows.append(first[["game_id", team_col, c]].set_axis(["game_id", "team", "player_id"], axis=1))
    return pd.concat(rows, ignore_index=True).dropna()


def build_player_games(ev: pd.DataFrame, season: str) -> pd.DataFrame:
    """One row per player-game: season, game_id, date, phase, team, opponent, is_home, player_id, started, minutes.

    Includes every player who appears in a lineup (``minutes`` may be 0 for a starter subbed out before the tip).
    """
    oc = _on_court_long(ev).groupby(["game_id", "team", "player_id"], as_index=False)["seconds"].sum()
    st = starters(ev).assign(started=True)
    pg = oc.merge(st, on=["game_id", "team", "player_id"], how="outer")
    pg["started"] = pg["started"].eq(True)
    pg["seconds"] = pg["seconds"].fillna(0)

    games = ev.drop_duplicates("game_id").set_index("game_id")[["date", "phase", "away_team", "home_team"]]
    pg = pg.join(games, on="game_id")
    pg["is_home"] = pg["team"].eq(pg["home_team"])
    pg["opponent"] = np.where(pg["is_home"], pg["away_team"], pg["home_team"])
    pg["minutes"] = pg["seconds"] / 60.0
    pg.insert(0, "season", season)
    cols = ["season", "game_id", "date", "phase", "team", "opponent", "is_home", "player_id", "started", "minutes"]
    return pg[cols].sort_values(["game_id", "team", "started", "minutes"], ascending=[True, True, False, False]) \
        .reset_index(drop=True)


def build_player_roles(player_games: pd.DataFrame, players: pd.DataFrame,
                       bench_pct_min: float = config.BENCH_PCT_MIN, min_gp: int = config.MIN_GP,
                       min_mpg: float = config.MIN_MPG) -> pd.DataFrame:
    """Per player-team-season role summary from regular-season games where the player logged time.

    Columns: GP, GS, bench_games, bench_pct, MPG, bench_MPG, minutes, bench_minutes, bench_eligible.
    The thresholds are parameters so the dashboard slider can recompute eligibility without rerunning the pipeline.
    """
    rs = player_games[(player_games["phase"] == "regular") & (player_games["minutes"] > 0)]
    g = rs.assign(bench=~rs["started"], bench_min=np.where(rs["started"], 0.0, rs["minutes"]))
    roles = g.groupby(["season", "player_id", "team"]).agg(
        GP=("game_id", "nunique"), GS=("started", "sum"), bench_games=("bench", "sum"),
        minutes=("minutes", "sum"), bench_minutes=("bench_min", "sum"),
    ).reset_index()
    roles["bench_pct"] = roles["bench_games"] / roles["GP"]
    roles["MPG"] = roles["minutes"] / roles["GP"]
    roles["bench_MPG"] = (roles["bench_minutes"] / roles["bench_games"]).where(roles["bench_games"] > 0)
    roles["bench_eligible"] = (roles["bench_pct"] >= bench_pct_min) & (roles["GP"] >= min_gp) & (roles["MPG"] >= min_mpg)
    roles = roles.merge(players[["player_id", "display_name"]], on="player_id", how="left")
    order = ["season", "player_id", "display_name", "team", "GP", "GS", "bench_games", "bench_pct", "MPG",
             "bench_MPG", "minutes", "bench_minutes", "bench_eligible"]
    return roles[order].sort_values(["bench_eligible", "minutes"], ascending=False).reset_index(drop=True)
