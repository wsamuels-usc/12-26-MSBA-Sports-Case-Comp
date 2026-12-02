"""Filter table (SPEC 6.0): additive counts per player under every filter combination, so the app never touches
raw possessions. The app sums rows for the selected filters and computes every rate from the sums.

Key (one row per combination that occurred):
    season · player_id · team · game_role · opp_lineup · opp_def · own_lineup · onoff

* ``game_role``: 'bench' or 'start' for the game the row comes from. Bench-eligible players are shown using only
  their bench games (CLAUDE.md), so the split must exist in the table.
* ``opp_lineup``: opposing starters on the floor: 'majority' (3-5), 'mixed' (1-2), 'bench' (0).
* ``opp_def``: the opponent's defense tier from the player's team's point of view (``ratings.opponent_defense_tiers``).
* ``own_lineup``: starters among the player's four teammates when he is on ('3plus', '1to2', 'none'); when he is
  off, starters among the five on the floor.
* ``onoff``: 'on' rows hold team results while he is on the floor plus his own box counts; 'off' rows hold team
  results while he is on the bench **in games he played** (so injuries and DNPs don't leak into the baseline).

Regular season only. This version (after Phase 2) has no game-situation dimension yet; Phase 3 adds it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TEAM_COUNTS = ["poss_o", "poss_d", "pts_for", "pts_against", "t_fga", "t_fgm", "t_3pa", "t_fta", "t_tov",
               "t_oreb", "t_dreb", "o_fga", "o_3pa", "o_oreb", "o_dreb", "seconds"]
ZONES = ["rim", "short_mid", "long_mid", "corner_3", "above_break_3"]
IND_COUNTS = (["fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "pts", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf",
               "charges_drawn", "assisted_fgm"] + [f"{z}_fga" for z in ZONES] + [f"{z}_fgm" for z in ZONES])
KEY = ["season", "player_id", "team", "game_role", "opp_lineup", "opp_def", "own_lineup", "onoff"]


def _bucket_opp(n: pd.Series) -> np.ndarray:
    return np.select([n >= 3, n >= 1], ["majority", "mixed"], default="bench")


def _bucket_own(n: pd.Series) -> np.ndarray:
    return np.select([n >= 3, n >= 1], ["3plus", "1to2"], default="none")


def _starter_count(ids: np.ndarray, games, teams, starters: dict) -> np.ndarray:
    """How many of the five ids in each row started that game for that team."""
    return np.array([sum(x in starters.get((g, t), ()) for x in row) for row, g, t in zip(ids, games, teams)],
                    dtype=np.int8)


def _team_units(poss: pd.DataFrame, stints: pd.DataFrame, starters: dict) -> pd.DataFrame:
    """Team-perspective rows: each possession twice (offense side, defense side) and each stint twice (seconds)."""
    z = np.zeros(len(poss), dtype=np.int32)
    off = pd.DataFrame({
        "game_id": poss["game_id"], "team": poss["offense"], "opponent": poss["defense"],
        "own_count": poss["off_starters"], "opp_count": poss["def_starters"],
        "poss_o": 1, "poss_d": 0, "pts_for": poss["off_pts"], "pts_against": poss["def_pts"],
        "t_fga": poss["off_fga"], "t_fgm": poss["off_fgm"], "t_3pa": poss["off_3pa"], "t_fta": poss["off_fta"],
        "t_tov": poss["off_tov"], "t_oreb": poss["off_oreb"], "t_dreb": z, "o_fga": z, "o_3pa": z, "o_oreb": z,
        "o_dreb": poss["def_dreb"], "seconds": z})
    off[[f"p{i}" for i in range(1, 6)]] = poss[[f"off_{i}" for i in range(1, 6)]].values
    dfn = pd.DataFrame({
        "game_id": poss["game_id"], "team": poss["defense"], "opponent": poss["offense"],
        "own_count": poss["def_starters"], "opp_count": poss["off_starters"],
        "poss_o": 0, "poss_d": 1, "pts_for": poss["def_pts"], "pts_against": poss["off_pts"],
        "t_fga": z, "t_fgm": z, "t_3pa": z, "t_fta": z, "t_tov": z, "t_oreb": z, "t_dreb": poss["def_dreb"],
        "o_fga": poss["off_fga"], "o_3pa": poss["off_3pa"], "o_oreb": poss["off_oreb"], "o_dreb": z, "seconds": z})
    dfn[[f"p{i}" for i in range(1, 6)]] = poss[[f"def_{i}" for i in range(1, 6)]].values

    parts = [off, dfn]
    for side, other in [("away", "home"), ("home", "away")]:
        own_ids = stints[[f"{side}_p{i}" for i in range(1, 6)]].values
        opp_ids = stints[[f"{other}_p{i}" for i in range(1, 6)]].values
        s = pd.DataFrame({"game_id": stints["game_id"], "team": stints[f"{side}_team"],
                          "opponent": stints[f"{other}_team"]})
        s["own_count"] = _starter_count(own_ids, s["game_id"], s["team"], starters)
        s["opp_count"] = _starter_count(opp_ids, s["game_id"], s["opponent"], starters)
        for c in TEAM_COUNTS:
            s[c] = 0
        s["seconds"] = stints["seconds"].values
        s[[f"p{i}" for i in range(1, 6)]] = own_ids
        parts.append(s)
    u = pd.concat(parts, ignore_index=True)
    return u[u[[f"p{i}" for i in range(1, 6)]].notna().all(axis=1)]


def _individual_events(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, credited player, stat) with the stat's value; the player's own box counts."""
    et = ev["event_type"]
    shot, ft = et.eq("shot"), et.eq("free throw")
    made = ev["shot_made"].eq(True)
    real_reb = et.eq("rebound") & ~ev["reb_dead_ball"] & ev["player_id"].notna()
    foul = et.eq("foul") & ~ev["event_subtype"].fillna("").str.contains("technical")
    specs = [  # (mask, id column, stat, value)
        (shot, "player_id", "fga", 1), (shot & made, "player_id", "fgm", 1),
        (shot & ev["is_three"], "player_id", "fg3a", 1), (shot & ev["is_three"] & made, "player_id", "fg3m", 1),
        (ft, "player_id", "fta", 1), (ft & ev["ft_made"].eq(True), "player_id", "ftm", 1),
        (shot | ft, "player_id", "pts", ev["points"]),
        (shot & made & ev["assist_id"].notna(), "player_id", "assisted_fgm", 1),
        (shot & made, "assist_id", "ast", 1),
        (et.eq("turnover"), "player_id", "tov", 1),
        (real_reb & ev["reb_side"].eq("offensive"), "player_id", "oreb", 1),
        (real_reb & ev["reb_side"].eq("defensive"), "player_id", "dreb", 1),
        (et.eq("turnover"), "steal_id", "stl", 1), (shot, "block_id", "blk", 1),
        (foul, "player_id", "pf", 1),
        (foul & ev["event_subtype"].eq("offensive charge"), "opponent_id", "charges_drawn", 1),
    ]
    for zname in ZONES:
        specs.append((shot & ev["shot_zone"].eq(zname), "player_id", f"{zname}_fga", 1))
        specs.append((shot & made & ev["shot_zone"].eq(zname), "player_id", f"{zname}_fgm", 1))
    rows = []
    for mask, col, stat, value in specs:
        m = mask & ev[col].notna()
        val = value[m].values if isinstance(value, pd.Series) else value
        rows.append(pd.DataFrame({"game_id": ev.loc[m, "game_id"].values, "poss_id": ev.loc[m, "poss_id"].values,
                                  "player_id": ev.loc[m, col].values, "stat": stat, "value": val}))
    return pd.concat(rows, ignore_index=True)


def build_filter_table(ev: pd.DataFrame, poss: pd.DataFrame, stints: pd.DataFrame, pg: pd.DataFrame,
                       tiers: pd.DataFrame, season: str) -> pd.DataFrame:
    """Build the season's filter table (see module docstring for the key and the on/off definitions).

    Regular season only for now; the playoff lens (SPEC 5, Should) will add a phase dimension.
    """
    rs_games = set(pg.loc[pg["phase"] == "regular", "game_id"])
    ev, poss = ev[ev["game_id"].isin(rs_games)], poss[poss["game_id"].isin(rs_games)]
    stints, pg = stints[stints["game_id"].isin(rs_games)], pg[pg["game_id"].isin(rs_games)]
    st = pg[pg["started"]]
    starters = st.groupby(["game_id", "team"])["player_id"].apply(frozenset).to_dict()
    tier = tiers.set_index(["team", "opponent"])["opp_def_tier"]
    # Everyone who appears in a lineup that game, including 3 zero-minute cameos in 2023-24 (e.g. subbed in for a
    # free-throw row or the last second of a period); they are part of a possession lineup, so they must be counted.
    played = pg[["game_id", "team", "player_id", "started"]]

    # ---- team results by context, for every lineup unit
    u = _team_units(poss, stints, starters)
    u["opp_def"] = tier.reindex(pd.MultiIndex.from_arrays([u["team"], u["opponent"]])).values
    u["opp_lineup"] = _bucket_opp(u["opp_count"])
    ctx = ["game_id", "team", "opp_lineup", "opp_def", "own_count"]
    pcols = [f"p{i}" for i in range(1, 6)]
    lu = u.groupby(ctx + pcols, dropna=False)[TEAM_COUNTS].sum().reset_index()
    team_ctx = lu.groupby(ctx, dropna=False)[TEAM_COUNTS].sum().reset_index()
    on = pd.concat([lu[ctx + [p] + TEAM_COUNTS].rename(columns={p: "player_id"}) for p in pcols])
    on = on.groupby(ctx + ["player_id"], dropna=False)[TEAM_COUNTS].sum().reset_index()

    # ---- off = team totals in games he played, minus his on-court share
    off = played[["game_id", "team", "player_id"]].merge(team_ctx, on=["game_id", "team"])
    sub = off[ctx + ["player_id"]].merge(on, on=ctx + ["player_id"], how="left").fillna(0)
    off[TEAM_COUNTS] = off[TEAM_COUNTS].values - sub[TEAM_COUNTS].values
    off = off[(off[TEAM_COUNTS] != 0).any(axis=1)]

    on = on.merge(played, on=["game_id", "team", "player_id"], how="inner")
    on["own_lineup"] = _bucket_own(on["own_count"] - on["started"].astype(int))
    off = off.merge(played[["game_id", "player_id", "started"]], on=["game_id", "player_id"])
    off["own_lineup"] = _bucket_own(off["own_count"])
    on["onoff"], off["onoff"] = "on", "off"

    # ---- the player's own box counts, in the context of the possession they happened in
    ind = _individual_events(ev).merge(played, on=["game_id", "player_id"], how="inner")
    p = poss.set_index("poss_id")
    is_off = p.loc[ind["poss_id"], "offense"].values == ind["team"].values
    own_count = np.where(is_off, p.loc[ind["poss_id"], "off_starters"].values, p.loc[ind["poss_id"], "def_starters"].values)
    opp_count = np.where(is_off, p.loc[ind["poss_id"], "def_starters"].values, p.loc[ind["poss_id"], "off_starters"].values)
    own_ids = np.where(is_off[:, None], p.loc[ind["poss_id"], [f"off_{i}" for i in range(1, 6)]].values,
                       p.loc[ind["poss_id"], [f"def_{i}" for i in range(1, 6)]].values)
    in_lineup = (own_ids == ind["player_id"].values[:, None]).any(axis=1)
    opponent = np.where(is_off, p.loc[ind["poss_id"], "defense"].values, p.loc[ind["poss_id"], "offense"].values)
    ind["opp_lineup"] = _bucket_opp(pd.Series(opp_count))
    ind["own_lineup"] = _bucket_own(pd.Series(own_count - (in_lineup & ind["started"].values).astype(int)))
    ind["opp_def"] = tier.reindex(pd.MultiIndex.from_arrays([ind["team"], opponent])).values
    ind["onoff"] = "on"
    ind = ind.pivot_table(index=["game_id", "team", "player_id", "started", "opp_lineup", "opp_def", "own_lineup", "onoff"],
                          columns="stat", values="value", aggfunc="sum", fill_value=0).reset_index()

    # ---- combine and collapse games
    full = pd.concat([on.drop(columns="own_count"), off.drop(columns="own_count"), ind], ignore_index=True)
    full["game_role"] = np.where(full["started"].astype(bool), "start", "bench")
    full["season"] = season
    for c in TEAM_COUNTS + IND_COUNTS:
        if c not in full:
            full[c] = 0
    out = full.groupby(KEY, dropna=False)[TEAM_COUNTS + IND_COUNTS].sum().reset_index()
    out[TEAM_COUNTS + IND_COUNTS] = out[TEAM_COUNTS + IND_COUNTS].fillna(0).astype(np.int32)
    return out
