"""Phase 4c: stability check. Which metrics measure the player and which mostly measure noise? (SPEC 3 Phase 4, 6.6)

* **Season to season** (the SPEC's check): correlate each metric for the same players in consecutive seasons.
  Needs two processed seasons; :func:`season_pairs` runs it for every consecutive pair available.
* **Split-half** (stand-in while only one season is processed): split the season's games into odd and even game
  numbers, recompute every metric on each half, and correlate the halves across players. The Spearman-Brown formula
  2r / (1 + r) turns the half-season correlation into the reliability of a full season.

Players count if they have at least ``min_minutes`` in each half (or season). A metric is flagged **noisy** when its
full-season reliability is below ``NOISY_BELOW``: most of the spread between players is then chance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.filter_table import OPP_DEF_TIERS, build_filter_table
from src.metrics import judged_rows
from src.rapm import Design, OFF, DEF, _prior_vector, fit as ridge_fit
from src.rates import METRICS, compute_rates, league_ts

NOISY_BELOW = 0.5
SKIP = {"minutes", "poss_on"}


def player_rates(ft: pd.DataFrame, roles: pd.DataFrame, bench_cutoff: float = config.BENCH_PCT_MIN) -> pd.DataFrame:
    """Every rate per player-team from a filter table: no garbage time, all opponents, judged games only."""
    base = ft[(ft["situation"] == "all") & ft["opp_def"].isin(OPP_DEF_TIERS)]
    rows = judged_rows(base, roles, bench_cutoff)
    lg = league_ts(base[base["onoff"] == "on"])
    from src.filter_table import IND_COUNTS, TEAM_COUNTS
    cnt = TEAM_COUNTS + IND_COUNTS
    on = rows[rows["onoff"] == "on"].groupby(["player_id", "team"])[cnt].sum()
    off = rows[rows["onoff"] == "off"].groupby(["player_id", "team"])[cnt].sum()
    return compute_rates(on, off, lg)


def _rapm_half(rows: pd.DataFrame, lam: float) -> pd.DataFrame:
    """Overall RAPM (o, d, net by player) on a subset of possessions, at a fixed lambda."""
    players = sorted(set(rows[OFF + DEF].to_numpy().ravel()))
    des = Design(rows, players)
    beta = ridge_fit(des, rows["ok"].to_numpy(dtype=float), lam, _prior_vector(players, None))
    k = len(players)
    return pd.DataFrame({"o": beta[:k], "d": -beta[k:2 * k]}, index=pd.Index(players, name="player_id")).assign(
        net=lambda x: x["o"] + x["d"])


def _correlate(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = []
    for c in cols:
        x = pd.concat([a[c], b[c]], axis=1, keys=["a", "b"]).replace([np.inf, -np.inf], np.nan).dropna()
        r = float(x["a"].corr(x["b"])) if len(x) > 10 else np.nan
        out.append({"metric": c, "players": len(x), "r": r})
    return pd.DataFrame(out)


def split_half(ev, poss, pg, tiers, ctx, roles, rapm_rows_df, lam: float, season: str,
               min_minutes: int = 300) -> pd.DataFrame:
    """Split-half reliability of every metric (see module docstring)."""
    games = pg.loc[pg["phase"] == "regular", "game_id"].drop_duplicates()
    half_of = (games.str[-4:].astype(int) % 2).set_axis(games.to_numpy())
    rates, rapm = [], []
    for h in (0, 1):
        g = set(half_of.index[half_of == h])
        ft = build_filter_table(ev[ev["game_id"].isin(g)], poss[poss["game_id"].isin(g)], pg[pg["game_id"].isin(g)],
                                tiers, ctx, season)
        r = player_rates(ft, roles)
        rates.append(r[r["minutes"] >= min_minutes])
        hr = rapm_rows_df[rapm_rows_df["game_id"].isin(g)].reset_index(drop=True)
        rh = _rapm_half(hr, lam)
        # RAPM by player: keep players with enough minutes in this half (from the rates table).
        keep = r.loc[r["minutes"] >= min_minutes].index.get_level_values("player_id").unique()
        rapm.append(rh.reindex(keep))
    metrics = [m for m in METRICS if m not in SKIP and m in rates[0]]
    res = pd.concat([_correlate(rates[0], rates[1], metrics),
                     _correlate(rapm[0], rapm[1], ["o", "d", "net"]).assign(
                         metric=lambda x: "rapm_" + x["metric"])], ignore_index=True)
    res["reliability_full_season"] = 2 * res["r"] / (1 + res["r"])
    res["noisy"] = res["reliability_full_season"] < NOISY_BELOW
    res["method"] = "split-half (odd vs even games)"
    res["season"] = season
    return res


def season_pairs(seasons: list[str], min_minutes: int = 500) -> pd.DataFrame | None:
    """Season-to-season correlation of every metric for each consecutive pair of processed seasons (SPEC 6.6).
    Returns None when fewer than two consecutive seasons have a ``player_metrics`` table."""
    have = [s for s in seasons if (config.season_dir(s) / "player_metrics.parquet").exists()]
    pairs = [(a, b) for a, b in zip(have, have[1:]) if int(b[:4]) == int(a[:4]) + 1]
    if not pairs:
        return None
    out = []
    for a, b in pairs:
        ma = pd.read_parquet(config.season_dir(a) / "player_metrics.parquet")
        mb = pd.read_parquet(config.season_dir(b) / "player_metrics.parquet")
        # One row per player: the team where he played the most minutes.
        pick = lambda m: m[m["minutes"] >= min_minutes].sort_values("minutes").groupby("player_id").tail(1).set_index("player_id")
        ma, mb = pick(ma), pick(mb)
        cols = [c for c in ma.columns if c in mb.columns and pd.api.types.is_float_dtype(ma[c])]
        out.append(_correlate(ma, mb, cols).assign(season_from=a, season_to=b))
    res = pd.concat(out, ignore_index=True)
    res["noisy"] = res["r"] < NOISY_BELOW
    return res
