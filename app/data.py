"""Data access for the dashboard: load processed tables, apply sidebar filters, sum counts, compute rates.

All heavy lifting happened in the pipeline; here we only filter the per-season filter table, **sum counts**, and turn
the sums into rates with ``src.rates`` (never averaging rates). Lineup-adjusted impact (RAPM), LBV and the shrunk
situational splits come from ``src.metrics.player_metrics`` on small precomputed tables, so they follow the
bench-% slider too.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from src import config, metrics
from src.filter_table import IND_COUNTS, OPP_DEF_TIERS, TEAM_COUNTS
from src.rates import compute_rates, league_ts
from src.situations import SITUATIONS

COUNTS = TEAM_COUNTS + IND_COUNTS

SITUATION = {label: key for key, label in SITUATIONS.items()}
OPP_LINEUP = {"All": None, "Majority starters (3-5 on the floor)": "majority", "Mixed (1-2 starters)": "mixed",
              "All-bench (0 starters)": "bench"}
OPP_DEF = {"All": None, "Top-10 team defense": "top10", "Middle-10": "mid10", "Bottom-10": "bottom",
           "Strong defenders on the floor": "strong", "Weak defenders on the floor": "weak"}
OWN_LINEUP = {"All": None, "With 3+ starters": "3plus", "With 1-2 starters": "1to2", "All-bench lineup": "none"}
ROLES = ["Bench-eligible", "Starters", "All players"]
#: Columns taken from the metrics table into the player table.
IMPACT_COLS = ["lbv", "lbv_lo", "lbv_hi", "over_repl_100", "rapm_o", "rapm_d", "rapm_net", "verdict", "on_net",
               "on_poss"]


@dataclass(frozen=True)
class Filters:
    """Everything selected in the sidebar. Frozen so it can key Streamlit's cache."""
    season: str
    team: str = "All teams"
    role: str = "Bench-eligible"
    bench_cutoff: float = config.BENCH_PCT_MIN
    min_minutes: int = 200
    situation: str = "all"
    opp_lineup: str | None = None
    opp_def: str | None = None
    own_lineup: str | None = None

    def context(self) -> dict[str, str | None]:
        return {"situation": self.situation, "opp_lineup": self.opp_lineup, "opp_def": self.opp_def,
                "own_lineup": self.own_lineup}


def available_seasons() -> list[str]:
    """Seasons whose Phase 4 outputs have been built, newest first."""
    seasons = [p.name for p in config.PROCESSED_DIR.iterdir() if (p / "player_metrics.parquet").exists()]
    return sorted(seasons, reverse=True)


@st.cache_data(show_spinner=False)
def load_season(season: str) -> dict:
    """Read the small processed tables the app needs for one season."""
    d = config.PROCESSED_DIR / season
    rd = lambda n: pd.read_parquet(d / f"{n}.parquet")  # noqa: E731
    return {
        "ft": rd("filter_table"), "roles": rd("player_roles"), "team_ratings": rd("team_ratings"),
        "rapm": rd("rapm"), "rapm_boot": rd("rapm_boot"), "repl_boot": rd("replacement_boot"),
        "splits": rd("player_splits"), "lbv_inputs": rd("lbv_inputs"),
        "log": json.loads((d / "rapm_log.json").read_text()), "stability": pd.read_csv(d / "stability.csv"),
    }


def role_groups(roles: pd.DataFrame, bench_cutoff: float) -> pd.DataFrame:
    """Label each player-team 'bench' (bench-eligible at this cutoff), 'starter' (same minimums, mostly starts),
    or 'other' (below the games/minutes minimums)."""
    r = roles.copy()
    enough = (r["GP"] >= config.MIN_GP) & (r["MPG"] >= config.MIN_MPG)
    r["group"] = "other"
    r.loc[enough & (r["bench_pct"] >= bench_cutoff), "group"] = "bench"
    r.loc[enough & (r["bench_pct"] < bench_cutoff), "group"] = "starter"
    return r


def player_rows(ft: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Filter-table rows each player is judged on: bench-eligible players use only the games they came off the
    bench (CLAUDE.md); everyone else uses all their games."""
    g = ft.merge(groups[["player_id", "team", "group"]], on=["player_id", "team"], how="left")
    g["group"] = g["group"].fillna("other")
    return g[(g["group"] != "bench") | (g["game_role"] == "bench")]


def apply_context(rows: pd.DataFrame, context: dict[str, str | None], skip: tuple[str, ...] = ()) -> pd.DataFrame:
    """Keep rows matching every selected context filter (None = 'All').

    Situations and the strong/weak-defender options are overlapping slices (``src/filter_table.py``), so exactly one
    situation is always selected, and opponent defense "All" means the three team-defense tiers only.
    """
    m = pd.Series(True, index=rows.index)
    for dim, val in context.items():
        if dim in skip:
            continue
        if dim == "opp_def" and val is None:
            m &= rows["opp_def"].isin(OPP_DEF_TIERS)
        elif val is not None:
            m &= rows[dim].eq(val)
    return rows[m]


def summarize(rows: pd.DataFrame, by: list[str], lg_ts: float, majority_rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Sum on/off counts by ``by`` and compute rates. ``majority_rows`` (rows ignoring the opponent-lineup filter)
    gives the share of minutes vs. opposing starters."""
    on = rows[rows["onoff"] == "on"].groupby(by)[COUNTS].sum()
    off = rows[rows["onoff"] == "off"].groupby(by)[COUNTS].sum()
    share = None
    if majority_rows is not None:
        # Computed over rows that ignore the opponent-lineup filter, so the share stays meaningful when that
        # filter is set (otherwise it would be trivially 0% or 100%).
        mr = majority_rows[majority_rows["onoff"] == "on"]
        tot = mr.groupby(by)["seconds"].sum()
        maj_s = mr[mr["opp_lineup"] == "majority"].groupby(by)["seconds"].sum()
        share = (maj_s.reindex(tot.index).fillna(0) / tot.where(tot > 0))
    return compute_rates(on, off, lg_ts, share)


@st.cache_data(show_spinner=False)
def season_league_ts(season: str) -> float:
    """League-average TS% for the season (all players, garbage time excluded, no other filters)."""
    ft = apply_context(load_season(season)["ft"], {"situation": "all", "opp_def": None})
    return league_ts(ft[ft["onoff"] == "on"])


@st.cache_data(show_spinner=False)
def impact_table(season: str, bench_cutoff: float) -> pd.DataFrame:
    """RAPM, LBV with its range, shrunk splits and verdict per player-team (``src.metrics.player_metrics``) at this
    bench-% cutoff. Not affected by the context filters: these are season numbers over the judged games."""
    d = load_season(season)
    overall = d["rapm"][d["rapm"]["context"] == "overall"][["player_id", "o", "d", "net"]]
    repl = pd.Series(d["log"]["replacement"])
    pm = metrics.player_metrics(d["roles"], overall, d["splits"], d["lbv_inputs"], d["rapm_boot"], repl,
                                d["repl_boot"], d["log"]["split_prior_poss"], bench_cutoff=bench_cutoff)
    return pm.set_index(["player_id", "team"])


@st.cache_data(show_spinner=False)
def player_table(f: Filters) -> pd.DataFrame:
    """One row per player-team under the sidebar filters: role info, every rate, and the season impact numbers.
    Not yet filtered by role, team or minimum minutes (callers do that), so it can also serve as the percentile
    peer pool."""
    data = load_season(f.season)
    groups = role_groups(data["roles"], f.bench_cutoff)
    rows = player_rows(data["ft"], groups)
    ctx = apply_context(rows, f.context())
    maj_rows = apply_context(rows, f.context(), skip=("opp_lineup",))
    t = summarize(ctx, ["player_id", "team"], season_league_ts(f.season), maj_rows)
    info = groups.set_index(["player_id", "team"])[["display_name", "GP", "GS", "bench_pct", "MPG", "group"]]
    t = t.join(info, how="left")
    t["group"] = t["group"].fillna("other")
    fallback = pd.Series(t.index.get_level_values("player_id").str.replace("N:", "").str.title(), index=t.index)
    t["display_name"] = t["display_name"].fillna(fallback)
    t["label"] = t["display_name"] + " (" + t.index.get_level_values("team") + ")"
    return t.join(impact_table(f.season, f.bench_cutoff)[IMPACT_COLS], how="left")


def filter_players(t: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Apply role, team and minimum-minutes filters to a player table."""
    keep = {"Bench-eligible": t["group"].eq("bench"), "Starters": t["group"].eq("starter"),
            "All players": pd.Series(True, index=t.index)}[f.role]
    if f.team != "All teams":
        keep &= t.index.get_level_values("team") == f.team
    return t[keep & (t["minutes"] >= f.min_minutes)]


def peers(t: pd.DataFrame, f: Filters, group: str) -> pd.DataFrame:
    """Percentile peer pool: every player in ``group`` ('bench' or 'starter') league-wide meeting the minutes bar."""
    return t[t["group"].eq(group) & (t["minutes"] >= f.min_minutes)]


def splits_for_player(f: Filters, player_id: str, team: str) -> pd.DataFrame:
    """One row per filter option (each dimension varied on its own, the others set to All) for one player."""
    data = load_season(f.season)
    groups = role_groups(data["roles"], f.bench_cutoff)
    rows = player_rows(data["ft"], groups)
    rows = rows[(rows["player_id"] == player_id) & (rows["team"] == team)]
    lg = season_league_ts(f.season)
    base = {"situation": "all", "opp_lineup": None, "opp_def": None, "own_lineup": None}
    out = []
    for dim, title, options in [("situation", "Game situation", SITUATION), ("opp_lineup", "Opponent lineup", OPP_LINEUP),
                                ("opp_def", "Opponent defense", OPP_DEF), ("own_lineup", "Own lineup", OWN_LINEUP)]:
        for label, val in options.items():
            if dim != "situation" and val is None:
                continue  # "All" is the situation row "All (garbage time excluded)"
            sub = apply_context(rows, {**base, dim: val})
            if sub.empty:
                continue
            r = summarize(sub.assign(k=0), ["k"], lg).iloc[0]
            out.append({"Filter": title, "Option": label, **r.to_dict()})
    return pd.DataFrame(out)


def rapm_contexts(season: str, player_id: str) -> pd.DataFrame:
    """The player's RAPM in each precomputed context (SPEC 6.3), indexed by context."""
    r = load_season(season)["rapm"]
    return r[r["player_id"] == player_id].set_index("context")


def noisy_metrics(season: str) -> set[str]:
    """Metric keys the stability check flags as noisy (``stability.csv``)."""
    s = load_season(season)["stability"]
    return set(s.loc[s["noisy"], "metric"])


def player_split_view(season: str, bench_cutoff: float, player_id: str, team: str) -> pd.DataFrame:
    """One player's situational splits (SPEC 3 Phase 4): raw and shrunk on-court net per 100, possessions, and his
    overall on-court net, over his judged games, garbage time excluded."""
    d = load_season(season)
    s = metrics.judged_rows(d["splits"], d["roles"], bench_cutoff)
    s = s[(s["player_id"] == player_id) & (s["team"] == team)]
    s = s.groupby(["split", "value"])[metrics.SPLIT_COUNTS].sum().reset_index()
    ov = s[s["split"] == "all"]
    if ov.empty:
        return pd.DataFrame()
    ov_net = float(metrics.net_rating(ov).iloc[0])
    x = s[s["split"] != "all"].copy()
    k = float(d["log"]["split_prior_poss"])
    x["net_raw"] = metrics.net_rating(x)
    x["poss"] = x["poss_o"] + x["poss_d"]
    x["net_shrunk"] = (x["poss"] * x["net_raw"].fillna(ov_net) + k * ov_net) / (x["poss"] + k)
    x["overall"] = ov_net
    x["dim_label"] = x["split"].map({k_: v[0] for k_, v in metrics.SPLITS.items()})
    x["label"] = [metrics.SPLITS[a][1].get(b, b) for a, b in zip(x["split"], x["value"])]
    order = {}
    for i, (dim, (_, vals)) in enumerate(metrics.SPLITS.items()):
        for j, v in enumerate(vals):
            order[(dim, v)] = i * 10 + j
    x["order"] = [order.get((a, b), 99) for a, b in zip(x["split"], x["value"])]
    return x.sort_values("order")
