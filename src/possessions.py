"""Phase 2a: split every game into possessions.

A possession ends on (CLAUDE.md "Possessions"):
  * a made field goal, unless an and-1 free throw follows (then the free throw ends it),
  * a turnover,
  * the made last free throw of a regular trip (technical, flagrant and clear-path free throws never end a possession,
    because the shooting team keeps or gets the ball back),
  * a defensive rebound (a real one: dead-ball rebounds after a missed non-final free throw don't count),
  * the end of a period.

Every event row is assigned to exactly one possession, so possession points add up to the final score.
Rows that sit between possessions without any offensive action (e.g. a technical free throw right before the buzzer)
are attached to the previous possession, so no points are lost and no phantom possessions are created.

**Lineup of a possession** = the 10 players on the row that ends it. For a free-throw trip that is the lineup at the
time of the foul (the source keeps that lineup on free-throw rows), which is the FT-at-time-of-foul rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.clean import period_start_seconds

AWAY_IDS = [f"away_{i}" for i in range(1, 6)]
HOME_IDS = [f"home_{i}" for i in range(1, 6)]
OFF_IDS = [f"off_{i}" for i in range(1, 6)]
DEF_IDS = [f"def_{i}" for i in range(1, 6)]


def _and1_shots(ev: pd.DataFrame) -> pd.Series:
    """Made shots followed by an and-1: a regular one-shot free throw by the same team at the same game second."""
    ft1 = ev[(ev["event_type"] == "free throw") & (ev["ft_kind"] == "regular") & (ev["ft_of"] == 1)]
    keys = set(zip(ft1["game_id"], ft1["game_s"], ft1["team"]))
    made = (ev["event_type"] == "shot") & ev["shot_made"].eq(True)
    hit = [k in keys for k in zip(ev["game_id"], ev["game_s"], ev["team"])]
    return made & pd.Series(hit, index=ev.index)


def tag_possessions(ev: pd.DataFrame) -> pd.DataFrame:
    """Add ``poss_id`` (global, increasing) and ``offense`` (team with the ball) to every event row."""
    ev = ev.copy()
    other = np.where(ev["team"].eq(ev["away_team"]), ev["home_team"], ev["away_team"])
    et = ev["event_type"]

    made_fg_end = (et == "shot") & ev["shot_made"].eq(True) & ~_and1_shots(ev)
    tov_end = (et == "turnover") & ev["team"].notna()
    ft_end = ev["ft_last_of_trip"] & ev["ft_made"].eq(True)
    dreb_end = (et == "rebound") & ev["reb_side"].eq("defensive") & ~ev["reb_dead_ball"] & ev["team"].notna()
    period_end = et == "end of period"
    ends = made_fg_end | tov_end | ft_end | dreb_end | period_end

    # Offense team for the possession each ending row closes.
    end_off = pd.Series(np.select([made_fg_end | tov_end | ft_end, dreb_end], [ev["team"], other], default=None),
                        index=ev.index, dtype="object")
    # Segment = rows up to and including an ending row. (Each game ends with "end of period", so segments
    # never cross games or periods.)
    seg = (ends.cumsum() - ends).astype(np.int64)
    ev["_seg"] = seg

    # Segments closed by the end of a period: offense = team of the last offensive action in the segment.
    off_action = ((et == "shot") | ((et == "free throw") & ev["ft_kind"].ne("technical")) | (et == "turnover")
                  | ((et == "rebound") & ev["reb_side"].eq("offensive") & ~ev["reb_dead_ball"]))
    last_action_team = ev["team"].where(off_action).groupby(seg).last()
    all_segs = pd.Index(np.unique(seg.values))
    # (Rows after a game's final "end of period", seen in 4 games of 2023-24, form a segment with no ending row.)
    seg_off = end_off[ends].groupby(seg[ends]).first().reindex(all_segs)
    seg_off = seg_off.where(seg_off.notna(), last_action_team.reindex(all_segs))

    # Orphan segments (no offensive action at all) join the previous possession in the same game.
    seg_game = ev.groupby("_seg")["game_id"].first()
    valid = seg_off.notna()
    seg_target = pd.Series(np.where(valid, seg_off.index, np.nan), index=seg_off.index)
    seg_target = seg_target.groupby(seg_game).ffill().groupby(seg_game).bfill().astype(np.int64)
    ev["poss_id"] = ev["_seg"].map(seg_target)
    ev["offense"] = ev["poss_id"].map(seg_off)
    return ev.drop(columns="_seg")


def build_possessions(ev: pd.DataFrame, player_games: pd.DataFrame) -> pd.DataFrame:
    """One row per possession with offense/defense teams, both lineups, points, box counts, game state and
    lineup composition (starters on the floor for each side).

    ``ev`` must already carry ``poss_id`` and ``offense`` (see :func:`tag_possessions`).
    """
    ev = ev.copy()
    ev["defense"] = np.where(ev["offense"].eq(ev["away_team"]), ev["home_team"], ev["away_team"])
    by_off = ev["team"].eq(ev["offense"])
    by_def = ev["team"].eq(ev["defense"])
    et = ev["event_type"]
    is_shot, is_ft = et.eq("shot"), et.eq("free throw")
    real_reb = et.eq("rebound") & ~ev["reb_dead_ball"] & ev["player_id"].notna()

    counts = pd.DataFrame({
        "poss_id": ev["poss_id"],
        "off_pts": ev["points"].where(by_off, 0), "def_pts": ev["points"].where(by_def, 0),
        "off_fga": is_shot & by_off, "off_fgm": is_shot & by_off & ev["shot_made"].eq(True),
        "off_3pa": ev["is_three"] & by_off, "off_3pm": ev["is_three"] & by_off & ev["shot_made"].eq(True),
        "off_fta": is_ft & by_off, "off_ftm": is_ft & by_off & ev["ft_made"].eq(True),
        "off_tov": et.eq("turnover") & by_off,
        "off_ast": is_shot & by_off & ev["assist_id"].notna(),
        "off_oreb": real_reb & ev["reb_side"].eq("offensive") & by_off,
        "def_dreb": real_reb & ev["reb_side"].eq("defensive") & by_def,
        "def_stl": ev["steal_id"].notna() & by_off,
        "def_blk": ev["block_id"].notna() & by_off,
    })
    agg = counts.groupby("poss_id").sum().astype(np.int32)

    # Lineup on the ending row; fall back to the last complete lineup when that row has a null slot (27 rows in 2023-24).
    lineup = ev[AWAY_IDS + HOME_IDS].where(ev["lineup_ok"]).groupby(ev["game_id"]).ffill()
    ev[AWAY_IDS + HOME_IDS] = lineup
    last = ev.groupby("poss_id").tail(1).set_index("poss_id")
    first = ev.groupby("poss_id").head(1).set_index("poss_id")

    p = pd.DataFrame(index=last.index)
    for c in ["season", "game_id", "date", "phase", "period", "away_team", "home_team", "offense", "defense"]:
        p[c] = last[c]
    p["off_home"] = p["offense"].eq(p["home_team"])
    off_is_home = p["off_home"].values[:, None]
    p[OFF_IDS] = np.where(off_is_home, last[HOME_IDS].values, last[AWAY_IDS].values)
    p[DEF_IDS] = np.where(off_is_home, last[AWAY_IDS].values, last[HOME_IDS].values)

    # Clock and game state at the start of the possession (score before its first row).
    p["end_s"] = last["game_s"]
    prev_end = p.groupby("game_id")["end_s"].shift(1)
    p["start_s"] = np.maximum(prev_end.fillna(0), period_start_seconds(p["period"]))
    first_pts = first["points"]
    away0 = first["away_score"] - np.where(first["team"].eq(first["away_team"]), first_pts, 0)
    home0 = first["home_score"] - np.where(first["team"].eq(first["home_team"]), first_pts, 0)
    p["margin_start"] = np.where(p["off_home"], home0 - away0, away0 - home0)  # offense minus defense
    reg_left = (4 * config.PERIOD_SECONDS - p["start_s"]).clip(lower=0)
    ot_left = config.OT_SECONDS - (p["start_s"] - period_start_seconds(p["period"]))
    p["sec_left_period"] = np.where(p["period"] <= 4,
                                    config.PERIOD_SECONDS - (p["start_s"] - period_start_seconds(p["period"])), ot_left)
    p["sec_left_game"] = np.where(p["period"] <= 4, reg_left, ot_left)
    p["ended_by"] = last["event_type"]
    p = p.join(agg)

    # Lineup composition: how many of that game's starters are on the floor for each side.
    st = player_games[player_games["started"]]
    starters = st.groupby(["game_id", "team"])["player_id"].apply(frozenset).to_dict()
    def n_starters(ids: np.ndarray, games: pd.Series, teams: pd.Series) -> np.ndarray:
        out = np.zeros(len(games), dtype=np.int8)
        for i, (g, t) in enumerate(zip(games, teams)):
            s = starters.get((g, t), frozenset())
            out[i] = sum(x in s for x in ids[i])
        return out
    p["off_starters"] = n_starters(p[OFF_IDS].values, p["game_id"], p["offense"])
    p["def_starters"] = n_starters(p[DEF_IDS].values, p["game_id"], p["defense"])
    p = p.reset_index()
    p["poss_num"] = p.groupby("game_id").cumcount() + 1
    return p


def formula_possessions(ev: pd.DataFrame) -> pd.DataFrame:
    """Per team-game possessions by the box-score estimate FGA + 0.44·FTA − OREB + TOV (cross-check only).

    Two versions: ``poss_formula`` subtracts player-credited offensive rebounds only (the CLAUDE.md formula);
    ``poss_formula_all_oreb`` also subtracts live-ball *team* offensive rebounds (e.g. a miss knocked out of bounds by
    the defense), which continue a possession just the same. In 2023-24 the first overstates possessions by ~3.4
    per team-game; the second agrees with the event count to within ~1%. FTA excludes technical free throws.
    """
    et = ev["event_type"]
    t = pd.DataFrame({
        "game_id": ev["game_id"], "team": ev["team"],
        "fga": et.eq("shot"),
        "fta": et.eq("free throw") & ev["ft_kind"].ne("technical"),
        "oreb": et.eq("rebound") & ev["reb_side"].eq("offensive") & ~ev["reb_dead_ball"] & ev["player_id"].notna(),
        "team_oreb": et.eq("rebound") & ev["reb_side"].eq("offensive") & ~ev["reb_dead_ball"] & ev["player_id"].isna(),
        "tov": et.eq("turnover"),
    }).dropna(subset=["team"])
    g = t.groupby(["game_id", "team"]).sum()
    g["poss_formula"] = g["fga"] + 0.44 * g["fta"] - g["oreb"] + g["tov"]
    g["poss_formula_all_oreb"] = g["poss_formula"] - g["team_oreb"]
    return g.reset_index()
