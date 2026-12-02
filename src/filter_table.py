"""Filter table (SPEC 6.0): additive counts per player under every filter combination, so the app never touches
raw possessions. The app sums rows for the selected filters and computes every rate from the sums.

Key (one row per combination that occurred):
    season · player_id · team · game_role · situation · opp_lineup · opp_def · own_lineup · onoff

* ``game_role``: 'bench' or 'start' for the game the row comes from. Bench-eligible players are shown using only
  their bench games (CLAUDE.md), so the split must exist in the table.
* ``situation``: game situation (``src/situations.py`` SITUATIONS, SPEC 6.1). **Options overlap, so each is its own
  slice: always select exactly one** ('all' = everything except garbage time).
* ``opp_lineup``: opposing starters on the floor: 'majority' (3-5), 'mixed' (1-2), 'bench' (0).
* ``opp_def``: the opponent's team defense tier ('top10', 'mid10', 'bottom'; ``ratings.opponent_defense_tiers``), or the
  defenders on the floor ('strong' / 'weak': the five opponents' average defense RAPM is in the top / bottom quartile,
  SPEC 6.2). **'strong'/'weak' rows repeat counts already in the tier rows**: for "All", sum the three tiers only.
* ``own_lineup``: starters among the player's four teammates when he is on ('3plus', '1to2', 'none'); when he is
  off, starters among the five on the floor.
* ``onoff``: 'on' rows hold team results while he is on the floor plus his own box counts; 'off' rows hold team
  results while he is on the bench **in games he played** (so injuries and DNPs don't leak into the baseline).

Minutes come from event rows (each row's duration goes to that row's lineup), so time can be tagged with the game
situation of the possession it belongs to. Regular season only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.situations import SITUATIONS, situation_masks

TEAM_COUNTS = ["poss_o", "poss_d", "pts_for", "pts_against", "t_fga", "t_fgm", "t_3pa", "t_fta", "t_tov",
               "t_oreb", "t_dreb", "o_fga", "o_3pa", "o_oreb", "o_dreb", "seconds"]
ZONES = ["rim", "short_mid", "long_mid", "corner_3", "above_break_3"]
IND_COUNTS = (["fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "pts", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf",
               "charges_drawn", "assisted_fgm", "rim_ast", "oreb_own"]
              + [f"{z}_fga" for z in ZONES] + [f"{z}_fgm" for z in ZONES])
KEY = ["season", "player_id", "team", "game_role", "situation", "opp_lineup", "opp_def", "own_lineup", "onoff"]
OPP_DEF_TIERS = ["top10", "mid10", "bottom"]
OPP_DEF_PLAYERS = ["strong", "weak"]
SIT_KEYS = list(SITUATIONS)
PCOLS = [f"p{i}" for i in range(1, 6)]
OFF_IDS = [f"off_{i}" for i in range(1, 6)]
DEF_IDS = [f"def_{i}" for i in range(1, 6)]


def _bucket_opp(n) -> np.ndarray:
    n = np.asarray(n)
    return np.select([n >= 3, n >= 1], ["majority", "mixed"], default="bench")


def _bucket_own(n) -> np.ndarray:
    n = np.asarray(n)
    return np.select([n >= 3, n >= 1], ["3plus", "1to2"], default="none")


def _starter_count(ids: np.ndarray, games: np.ndarray, teams: np.ndarray, starter_keys: np.ndarray) -> np.ndarray:
    """How many of the five ids in each row started that game for that team (all integer codes)."""
    keys = _skey(games[:, None], teams[:, None], ids)
    return np.isin(keys, starter_keys).sum(axis=1).astype(np.int8)


def _skey(game, team, player) -> np.ndarray:
    """One integer per (game, team, player) code triple."""
    return (np.asarray(game, dtype=np.int64) * 64 + np.asarray(team, dtype=np.int64)) * 8192 + np.asarray(player, dtype=np.int64)


def _bits(ctx: pd.DataFrame, side: str) -> np.ndarray:
    """Situation membership as a bitmask (bit i = SIT_KEYS[i]) for rows of the possession context."""
    masks = situation_masks(ctx, side)
    out = np.zeros(len(ctx), dtype=np.int64)
    for i, k in enumerate(SIT_KEYS):
        out |= masks[k].astype(np.int64) << i
    return out


class DefenderBuckets:
    """'strong' / 'weak' / 'mid' for a five-man lineup from its players' average defense RAPM (SPEC 6.2).

    Quartile cut points are taken over every lineup-possession of the season (both lineups of every possession).
    Players without an estimate count as league average (0). ``drapm=None`` turns the option off (all 'mid').
    ``drapm`` is indexed by player code (see ``build_filter_table``).
    """

    def __init__(self, drapm: np.ndarray | None, poss: pd.DataFrame):
        self.drapm = drapm
        if drapm is not None:
            v = np.concatenate([self.avg(poss[OFF_IDS].to_numpy()), self.avg(poss[DEF_IDS].to_numpy())])
            self.lo, self.hi = np.quantile(v, [0.25, 0.75])

    def avg(self, ids: np.ndarray) -> np.ndarray:
        return self.drapm[ids].mean(axis=1)

    def bucket(self, ids: np.ndarray) -> np.ndarray:
        """0 = mid, 1 = strong, 2 = weak."""
        if self.drapm is None:
            return np.zeros(len(ids), dtype=np.int8)
        a = self.avg(ids)
        return np.select([a >= self.hi, a <= self.lo], [1, 2], default=0).astype(np.int8)


DQ_LABEL = {1: "strong", 2: "weak"}


def _team_units(poss, ctx, ev, starter_keys, dq: DefenderBuckets) -> pd.DataFrame:
    """Team-perspective units: each possession twice (offense side, defense side) and each timed event row twice
    (seconds), with the situation bitmask and the opposing defenders' bucket."""
    pc = ctx.set_index("poss_id").loc[poss["poss_id"]].reset_index()
    z = np.zeros(len(poss), dtype=np.int32)
    off = pd.DataFrame({
        "game_id": poss["game_id"].to_numpy(), "team": poss["offense"].to_numpy(), "opponent": poss["defense"].to_numpy(),
        "own_count": poss["off_starters"].to_numpy(), "opp_count": poss["def_starters"].to_numpy(),
        "bits": _bits(pc, "off"), "dq": dq.bucket(poss[DEF_IDS].to_numpy()),
        "poss_o": 1, "poss_d": 0, "pts_for": poss["off_pts"].to_numpy(), "pts_against": poss["def_pts"].to_numpy(),
        "t_fga": poss["off_fga"].to_numpy(), "t_fgm": poss["off_fgm"].to_numpy(), "t_3pa": poss["off_3pa"].to_numpy(),
        "t_fta": poss["off_fta"].to_numpy(), "t_tov": poss["off_tov"].to_numpy(), "t_oreb": poss["off_oreb"].to_numpy(),
        "t_dreb": z, "o_fga": z, "o_3pa": z, "o_oreb": z, "o_dreb": poss["def_dreb"].to_numpy(), "seconds": z})
    off[PCOLS] = poss[OFF_IDS].to_numpy()
    dfn = pd.DataFrame({
        "game_id": poss["game_id"].to_numpy(), "team": poss["defense"].to_numpy(), "opponent": poss["offense"].to_numpy(),
        "own_count": poss["def_starters"].to_numpy(), "opp_count": poss["off_starters"].to_numpy(),
        "bits": _bits(pc, "def"), "dq": dq.bucket(poss[OFF_IDS].to_numpy()),
        "poss_o": 0, "poss_d": 1, "pts_for": poss["def_pts"].to_numpy(), "pts_against": poss["off_pts"].to_numpy(),
        "t_fga": z, "t_fgm": z, "t_3pa": z, "t_fta": z, "t_tov": z, "t_oreb": z, "t_dreb": poss["def_dreb"].to_numpy(),
        "o_fga": poss["off_fga"].to_numpy(), "o_3pa": poss["off_3pa"].to_numpy(), "o_oreb": poss["off_oreb"].to_numpy(),
        "o_dreb": z, "seconds": z})
    dfn[PCOLS] = poss[DEF_IDS].to_numpy()
    parts = [off, dfn]

    # Seconds: every timed event row, credited to that row's own lineup (as in player_games).
    e = ev[ev["lineup_ok"] & (ev["play_len_s"] > 0)]
    ec = ctx.set_index("poss_id").loc[e["poss_id"]].reset_index()
    bits_off, bits_def = _bits(ec, "off"), _bits(ec, "def")
    for side, other in [("away", "home"), ("home", "away")]:
        own_ids = e[[f"{side}_{i}" for i in range(1, 6)]].to_numpy().astype(np.int64)
        opp_ids = e[[f"{other}_{i}" for i in range(1, 6)]].to_numpy().astype(np.int64)
        s = pd.DataFrame({"game_id": e["game_id"].to_numpy(), "team": e[f"{side}_team"].to_numpy(),
                          "opponent": e[f"{other}_team"].to_numpy()})
        s["own_count"] = _starter_count(own_ids, s["game_id"].to_numpy(), s["team"].to_numpy(), starter_keys)
        s["opp_count"] = _starter_count(opp_ids, s["game_id"].to_numpy(), s["opponent"].to_numpy(), starter_keys)
        s["bits"] = np.where(e["offense"].to_numpy() == s["team"].to_numpy(), bits_off, bits_def)
        s["dq"] = dq.bucket(opp_ids)
        for c in TEAM_COUNTS:
            s[c] = 0
        s["seconds"] = e["play_len_s"].to_numpy()
        s[PCOLS] = own_ids
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def _expand(df: pd.DataFrame, tier: np.ndarray) -> pd.DataFrame:
    """One copy of each row per game situation it belongs to (from ``bits``), then an extra copy for 'strong'/'weak'
    defenders on top of the team-defense tier (both stored in ``opp_def``). ``tier[team, opponent]`` = tier label."""
    df = df.copy()
    df["tier"] = tier[df["team"].to_numpy(), df["opponent"].to_numpy()]
    parts = []
    for i, k in enumerate(SIT_KEYS):
        m = ((df["bits"].to_numpy() >> i) & 1).astype(bool)
        if m.any():
            parts.append(df[m].assign(situation=k))
    x = pd.concat(parts, ignore_index=True)
    tiers = x.assign(opp_def=x["tier"])
    players = x[x["dq"] > 0]
    x = pd.concat([tiers, players.assign(opp_def=players["dq"].map(DQ_LABEL))], ignore_index=True)
    return x.drop(columns=["tier", "dq", "bits"])


def _individual_events(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, credited player, stat) with the stat's value; the player's own box counts."""
    et = ev["event_type"]
    shot, ft = et.eq("shot"), et.eq("free throw")
    made = ev["shot_made"].eq(True)
    real_reb = et.eq("rebound") & ~ev["reb_dead_ball"] & ev["player_id"].notna()
    foul = et.eq("foul") & ~ev["event_subtype"].fillna("").str.contains("technical")
    # Who took the last shot or free throw before each row (for "offensive rebound of his own miss").
    last_shooter = ev["player_id"].where(shot | ft).groupby(ev["game_id"]).ffill()
    specs = [  # (mask, id column, stat, value)
        (shot, "player_id", "fga", 1), (shot & made, "player_id", "fgm", 1),
        (shot & ev["is_three"], "player_id", "fg3a", 1), (shot & ev["is_three"] & made, "player_id", "fg3m", 1),
        (ft, "player_id", "fta", 1), (ft & ev["ft_made"].eq(True), "player_id", "ftm", 1),
        (shot | ft, "player_id", "pts", ev["points"]),
        (shot & made & ev["assist_id"].notna(), "player_id", "assisted_fgm", 1),
        (shot & made, "assist_id", "ast", 1),
        (shot & made & ev["shot_zone"].eq("rim"), "assist_id", "rim_ast", 1),
        (et.eq("turnover"), "player_id", "tov", 1),
        (real_reb & ev["reb_side"].eq("offensive"), "player_id", "oreb", 1),
        (real_reb & ev["reb_side"].eq("offensive") & last_shooter.eq(ev["player_id"]), "player_id", "oreb_own", 1),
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


def build_filter_table(ev: pd.DataFrame, poss: pd.DataFrame, pg: pd.DataFrame, tiers: pd.DataFrame,
                       ctx: pd.DataFrame, season: str, drapm: pd.Series | None = None) -> pd.DataFrame:
    """Build the season's filter table (see module docstring for the key and the on/off definitions).

    ``ctx``: possession context (Phase 3). ``drapm``: defense RAPM by player for the strong/weak-defenders option
    (previous season's when available, SPEC 6.2); None leaves the option out.
    """
    rs_games = set(pg.loc[pg["phase"] == "regular", "game_id"])
    ev, poss = ev[ev["game_id"].isin(rs_games)], poss[poss["game_id"].isin(rs_games)]
    pg = pg[pg["game_id"].isin(rs_games)]

    # Integer codes for players, games and teams: the expanded tables have millions of rows, and string ids would
    # not fit in memory on a laptop.
    players = pd.Index(sorted(set(pg["player_id"]) | set(poss[OFF_IDS + DEF_IDS].to_numpy().ravel())))
    games = pd.Index(sorted(rs_games))
    teams = pd.Index(sorted(set(pg["team"])))
    pcode = lambda x: players.get_indexer(np.asarray(x).ravel()).reshape(np.shape(x)).astype(np.int32)
    poss = poss.copy()
    poss[OFF_IDS + DEF_IDS] = pcode(poss[OFF_IDS + DEF_IDS].to_numpy())
    for c in ["game_id"]:
        poss[c] = games.get_indexer(poss[c])
    for c in ["offense", "defense"]:
        poss[c] = teams.get_indexer(poss[c])
    lineup_cols = [f"{s}_{i}" for s in ("away", "home") for i in range(1, 6)]
    ev = ev[["game_id", "poss_id", "offense", "away_team", "home_team", "lineup_ok", "play_len_s", "event_type",
             "event_subtype", "player_id", "assist_id", "steal_id", "block_id", "opponent_id", "shot_made", "is_three",
             "ft_made", "points", "shot_zone", "reb_side", "reb_dead_ball"] + lineup_cols].copy()
    ok = ev["lineup_ok"].to_numpy()
    ev.loc[ok, lineup_cols] = pcode(ev.loc[ok, lineup_cols].to_numpy())
    ev["game_id"] = games.get_indexer(ev["game_id"])
    for c in ["offense", "away_team", "home_team"]:
        ev[c] = teams.get_indexer(ev[c])
    pg = pg.assign(player_id=pcode(pg["player_id"].to_numpy()), game_id=games.get_indexer(pg["game_id"]),
                   team=teams.get_indexer(pg["team"]))
    st = pg[pg["started"]]
    starter_keys = np.unique(_skey(st["game_id"], st["team"], st["player_id"]))
    tier = np.full((len(teams), len(teams)), None, dtype=object)
    tt = tiers[tiers["team"].isin(teams) & tiers["opponent"].isin(teams)]
    tier[teams.get_indexer(tt["team"]), teams.get_indexer(tt["opponent"])] = tt["opp_def_tier"].to_numpy()
    played = pg[["game_id", "team", "player_id", "started"]]
    dr = None
    if drapm is not None:
        dr = drapm.reindex(players).fillna(0.0).to_numpy()
    dq = DefenderBuckets(dr, poss)

    # ---- team results by context, for every lineup unit; collapse identical units before expanding slices
    u = _team_units(poss, ctx, ev, starter_keys, dq)
    u[PCOLS] = u[PCOLS].astype(np.int32)
    grp = ["game_id", "team", "opponent", "own_count", "opp_count", "bits", "dq"] + PCOLS
    u = u.groupby(grp, dropna=False)[TEAM_COUNTS].sum().reset_index()
    u = _expand(u, tier)
    u["opp_lineup"] = _bucket_opp(u["opp_count"])
    ctxk = ["game_id", "team", "situation", "opp_lineup", "opp_def", "own_count"]
    lu = u.groupby(ctxk + PCOLS, dropna=False)[TEAM_COUNTS].sum().reset_index()
    team_ctx = lu.groupby(ctxk, dropna=False)[TEAM_COUNTS].sum().reset_index()
    on = pd.concat([lu[ctxk + [p] + TEAM_COUNTS].rename(columns={p: "player_id"}) for p in PCOLS])
    on = on.groupby(ctxk + ["player_id"], dropna=False)[TEAM_COUNTS].sum().reset_index()

    # ---- off = team totals in games he played, minus his on-court share
    off = played[["game_id", "team", "player_id"]].merge(team_ctx, on=["game_id", "team"])
    sub = off[ctxk + ["player_id"]].merge(on, on=ctxk + ["player_id"], how="left").fillna(0)
    off[TEAM_COUNTS] = off[TEAM_COUNTS].values - sub[TEAM_COUNTS].values
    off = off[(off[TEAM_COUNTS] != 0).any(axis=1)]

    on = on.merge(played, on=["game_id", "team", "player_id"], how="inner")
    on["own_lineup"] = _bucket_own(on["own_count"] - on["started"].astype(int))
    off = off.merge(played[["game_id", "player_id", "started"]], on=["game_id", "player_id"])
    off["own_lineup"] = _bucket_own(off["own_count"])
    on["onoff"], off["onoff"] = "on", "off"

    # ---- the player's own box counts, in the context of the possession they happened in
    ind = _individual_events(ev)
    ind["player_id"] = pcode(ind["player_id"].to_numpy())
    ind = ind[ind["player_id"] >= 0].merge(played, on=["game_id", "player_id"], how="inner")
    p = poss.set_index("poss_id").loc[ind["poss_id"]]
    pc = ctx.set_index("poss_id").loc[ind["poss_id"]].reset_index()
    is_off = p["offense"].to_numpy() == ind["team"].to_numpy()
    own_count = np.where(is_off, p["off_starters"].to_numpy(), p["def_starters"].to_numpy())
    opp_count = np.where(is_off, p["def_starters"].to_numpy(), p["off_starters"].to_numpy())
    own_ids = np.where(is_off[:, None], p[OFF_IDS].to_numpy(), p[DEF_IDS].to_numpy())
    opp_ids = np.where(is_off[:, None], p[DEF_IDS].to_numpy(), p[OFF_IDS].to_numpy())
    in_lineup = (own_ids == ind["player_id"].to_numpy()[:, None]).any(axis=1)
    ind["opponent"] = np.where(is_off, p["defense"].to_numpy(), p["offense"].to_numpy())
    ind["bits"] = np.where(is_off, _bits(pc, "off"), _bits(pc, "def"))
    ind["dq"] = dq.bucket(opp_ids)
    ind["opp_lineup"] = _bucket_opp(opp_count)
    ind["own_lineup"] = _bucket_own(own_count - (in_lineup & ind["started"].to_numpy()).astype(int))
    ind = ind.groupby(["game_id", "team", "opponent", "player_id", "started", "opp_lineup", "own_lineup", "bits",
                       "dq", "stat"])["value"].sum().reset_index()
    ind = _expand(ind, tier)
    ind["onoff"] = "on"
    ind = ind.pivot_table(index=["game_id", "team", "player_id", "started", "situation", "opp_lineup", "opp_def",
                                 "own_lineup", "onoff"],
                          columns="stat", values="value", aggfunc="sum", fill_value=0).reset_index()

    # ---- combine and collapse games
    full = pd.concat([on.drop(columns="own_count"), off.drop(columns="own_count"), ind], ignore_index=True)
    full["game_role"] = np.where(full["started"].astype(bool), "start", "bench")
    full["season"] = season
    full["player_id"] = players[full["player_id"].astype(int).to_numpy()]
    full["team"] = teams[full["team"].astype(int).to_numpy()]
    for c in TEAM_COUNTS + IND_COUNTS:
        if c not in full:
            full[c] = 0
    out = full.groupby(KEY, dropna=False)[TEAM_COUNTS + IND_COUNTS].sum().reset_index()
    out[TEAM_COUNTS + IND_COUNTS] = out[TEAM_COUNTS + IND_COUNTS].fillna(0).astype(np.int32)
    return out
