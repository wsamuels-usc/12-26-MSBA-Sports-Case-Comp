"""Data access for the dashboard: load processed tables, apply sidebar filters, sum counts, compute rates.

All heavy lifting happened in the pipeline; here we only filter the per-season filter table, **sum counts**, and turn
the sums into rates with ``src.rates`` (never averaging rates).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from src import config
from src.filter_table import IND_COUNTS, TEAM_COUNTS
from src.rates import compute_rates, league_ts

COUNTS = TEAM_COUNTS + IND_COUNTS
CONTEXT_DIMS = ["opp_lineup", "opp_def", "own_lineup"]

OPP_LINEUP = {"All": None, "Majority starters (3-5 on the floor)": "majority", "Mixed (1-2 starters)": "mixed",
              "All-bench (0 starters)": "bench"}
OPP_DEF = {"All": None, "Top-10 team defense": "top10", "Middle-10": "mid10", "Bottom-10": "bottom"}
OWN_LINEUP = {"All": None, "With 3+ starters": "3plus", "With 1-2 starters": "1to2", "All-bench lineup": "none"}
ROLES = ["Bench-eligible", "Starters", "All players"]


@dataclass(frozen=True)
class Filters:
    """Everything selected in the sidebar. Frozen so it can key Streamlit's cache."""
    season: str
    team: str = "All teams"
    role: str = "Bench-eligible"
    bench_cutoff: float = config.BENCH_PCT_MIN
    min_minutes: int = 200
    opp_lineup: str | None = None
    opp_def: str | None = None
    own_lineup: str | None = None

    def context(self) -> dict[str, str | None]:
        return {"opp_lineup": self.opp_lineup, "opp_def": self.opp_def, "own_lineup": self.own_lineup}


def available_seasons() -> list[str]:
    """Seasons whose filter table has been built, newest first."""
    seasons = [p.name for p in config.PROCESSED_DIR.iterdir() if (p / "filter_table.parquet").exists()]
    return sorted(seasons, reverse=True)


@st.cache_data(show_spinner=False)
def load_season(season: str) -> dict[str, pd.DataFrame]:
    """Read the small processed tables the app needs for one season."""
    d = config.PROCESSED_DIR / season
    ft = pd.read_parquet(d / "filter_table.parquet")
    # Interim guard until the app reads the Phase 4 slices: one situation slice, team-defense tiers only.
    ft = ft[(ft["situation"] == "all") & ft["opp_def"].isin(["top10", "mid10", "bottom"])]
    return {
        "ft": ft,
        "roles": pd.read_parquet(d / "player_roles.parquet"),
        "team_ratings": pd.read_parquet(d / "team_ratings.parquet"),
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
    """Keep rows matching every selected context filter (a None value means 'All')."""
    m = pd.Series(True, index=rows.index)
    for dim, val in context.items():
        if val is not None and dim not in skip:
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
    """League-average TS% for the season (all players, all games, no filters)."""
    ft = load_season(season)["ft"]
    return league_ts(ft[ft["onoff"] == "on"])


@st.cache_data(show_spinner=False)
def player_table(f: Filters) -> pd.DataFrame:
    """One row per player-team under the sidebar filters: role info plus every rate. Not yet filtered by role,
    team or minimum minutes (callers do that), so it can also serve as the percentile peer pool."""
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
    return t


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
    out = []
    for dim, title, options in [("opp_lineup", "Opponent lineup", OPP_LINEUP), ("opp_def", "Opponent defense", OPP_DEF),
                                ("own_lineup", "Own lineup", OWN_LINEUP)]:
        for label, val in options.items():
            sub = rows if val is None else rows[rows[dim] == val]
            if sub.empty:
                continue
            r = summarize(sub.assign(k=0), ["k"], lg).iloc[0]
            out.append({"Filter": title, "Option": label, **r.to_dict()})
    return pd.DataFrame(out)
