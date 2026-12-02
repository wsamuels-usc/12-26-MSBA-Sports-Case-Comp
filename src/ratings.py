"""Phase 2c: team ratings per season and opponent defense tiers.

* ORtg / DRtg = points per 100 possessions (event-counted possessions from ``src/possessions.py``); Net = ORtg − DRtg;
  Pace = possessions per 48 minutes. Regular season only.
* **Opponent defense tiers** (SPEC 6.2): for a player on team T, each opponent U is ranked by U's DRtg computed
  **without U's games against T**, so T's own offense never shapes the tier of its opponents. The 29 possible
  opponents are split into top-10, middle-10 and bottom-9 by that rank.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def team_points(poss: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: possessions on offense/defense and points scored/allowed (including points scored while on
    defense, such as technical free throws, so the totals equal the final score)."""
    off = poss.groupby(["season", "phase", "game_id", "offense", "defense"]).agg(
        poss_off=("poss_id", "size"), pts_as_off=("off_pts", "sum"), opp_pts_as_def=("def_pts", "sum"))
    off = off.reset_index().rename(columns={"offense": "team", "defense": "opponent"})
    d = off.rename(columns={"team": "opponent", "opponent": "team", "poss_off": "poss_def",
                            "pts_as_off": "opp_pts_as_off", "opp_pts_as_def": "pts_as_def"})
    tg = off.merge(d, on=["season", "phase", "game_id", "team", "opponent"], how="outer").fillna(0)
    tg["pts"] = tg["pts_as_off"] + tg["pts_as_def"]
    tg["opp_pts"] = tg["opp_pts_as_off"] + tg["opp_pts_as_def"]
    return tg[["season", "phase", "game_id", "team", "opponent", "poss_off", "poss_def", "pts", "opp_pts"]]


def team_ratings(team_games: pd.DataFrame, game_seconds: pd.Series) -> pd.DataFrame:
    """Season ORtg, DRtg, Net, Pace and ranks per team (regular season)."""
    rs = team_games[team_games["phase"] == "regular"].copy()
    rs["seconds"] = rs["game_id"].map(game_seconds)
    r = rs.groupby(["season", "team"]).agg(games=("game_id", "nunique"), poss_off=("poss_off", "sum"),
                                           poss_def=("poss_def", "sum"), pts=("pts", "sum"),
                                           opp_pts=("opp_pts", "sum"), seconds=("seconds", "sum")).reset_index()
    r["ORtg"] = 100 * r["pts"] / r["poss_off"]
    r["DRtg"] = 100 * r["opp_pts"] / r["poss_def"]
    r["Net"] = r["ORtg"] - r["DRtg"]
    r["Pace"] = (r["poss_off"] + r["poss_def"]) / 2 / (r["seconds"] / 2880)
    r["DRtg_rank"] = r.groupby("season")["DRtg"].rank(method="min").astype(int)
    r["ORtg_rank"] = r.groupby("season")["ORtg"].rank(method="min", ascending=False).astype(int)
    return r.sort_values(["season", "DRtg"]).reset_index(drop=True)


def opponent_defense_tiers(team_games: pd.DataFrame) -> pd.DataFrame:
    """For every (team, opponent) pair: the opponent's DRtg excluding games against ``team``, its rank among the
    29 possible opponents (1 = best defense) and its tier: 'top10', 'mid10' or 'bottom'."""
    rs = team_games[team_games["phase"] == "regular"]
    rows = []
    for season, s in rs.groupby("season"):
        teams = sorted(s["team"].unique())
        for t in teams:
            others = s[(s["team"] != t) & (s["opponent"] != t)]
            d = others.groupby("team")[["opp_pts", "poss_def"]].sum()
            drtg = (100 * d["opp_pts"] / d["poss_def"]).rename("opp_drtg_excl")
            rank = drtg.rank(method="min").astype(int)
            tier = np.select([rank <= 10, rank <= 20], ["top10", "mid10"], default="bottom")
            rows.append(pd.DataFrame({"season": season, "team": t, "opponent": drtg.index,
                                      "opp_drtg_excl": drtg.values, "opp_def_rank": rank.values, "opp_def_tier": tier}))
    return pd.concat(rows, ignore_index=True)
