"""Rate metrics computed from summed filter-table counts (SPEC 6.3, 6.4).

Every function takes counts that were **summed first** across games/filters and only then turns them into rates;
rates are never averaged across rows (SPEC 6.0). ``METRICS`` holds the plain-English label, definition, format and
direction of every metric, so the dashboard shows the same wording everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ZONES = {"rim": "At the rim (0-4 ft)", "short_mid": "Short mid-range (4-14 ft)", "long_mid": "Long 2 (14+ ft)",
         "corner_3": "Corner 3", "above_break_3": "Above-the-break 3"}


@dataclass(frozen=True)
class Metric:
    """Display metadata for one metric."""
    label: str
    definition: str
    fmt: str               # python format spec, e.g. "{:+.1f}"
    higher_is_better: bool = True


METRICS: dict[str, Metric] = {
    # Headline and lineup-adjusted impact (Phase 4; from player_metrics, not from the filter table)
    "lbv": Metric("LBV (points over replacement)", "Leverage-Weighted Bench Value: (RAPM - replacement level) x his possessions weighted by leverage, over the games he is judged on (bench games for bench players). Season points added vs. a replacement player; close late-game possessions count more, garbage time ~0.", "{:+.0f}"),
    "over_repl_100": Metric("Impact over replacement, per 100", "Net RAPM minus replacement level (players outside each team's top 9 by minutes), per 100 possessions.", "{:+.1f}"),
    "rapm_net": Metric("Lineup-adjusted impact (RAPM net)", "Points per 100 possessions he adds over an average player, adjusted for the 9 other players on the floor (ridge regression on every possession).", "{:+.1f}"),
    "rapm_o": Metric("Lineup-adjusted offense (RAPM)", "Offensive part of RAPM: points per 100 his team scores above average because of him.", "{:+.1f}"),
    "rapm_d": Metric("Lineup-adjusted defense (RAPM)", "Defensive part of RAPM: points per 100 his team allows below average because of him (positive = good).", "{:+.1f}"),
    # On/off (team results with him on the floor vs. on the bench, same games)
    "net_on": Metric("Team net rating with him on", "Team points scored minus allowed per 100 possessions while he is on the floor.", "{:+.1f}"),
    "net_onoff": Metric("Net on/off", "Team net rating with him on minus with him off (same games). Raw: not adjusted for teammates or opponents.", "{:+.1f}"),
    "off_onoff": Metric("Offense on/off", "Team points scored per 100 possessions, on minus off.", "{:+.1f}"),
    "def_onoff": Metric("Defense on/off", "Team points allowed per 100 possessions, off minus on (positive = the team defends better with him on).", "{:+.1f}"),
    "ortg_on": Metric("Team offense with him on", "Team points scored per 100 offensive possessions while he is on.", "{:.1f}"),
    "drtg_on": Metric("Team defense with him on", "Team points allowed per 100 defensive possessions while he is on (lower is better).", "{:.1f}", False),
    "share_vs_starters": Metric("Minutes vs. opposing starters", "Share of his minutes with 3+ of the opponent's starters on the floor. Low shares inflate raw on/off.", "{:.0%}"),
    # Scoring efficiency
    "ts": Metric("Scoring efficiency (TS%)", "Points / (2 x (FGA + 0.44 x FTA)). Counts 3s and free throws.", "{:.1%}"),
    "rts": Metric("Scoring efficiency vs. league", "TS% minus the season's league-average TS%.", "{:+.1%}"),
    "efg": Metric("Effective FG%", "(FGM + 0.5 x 3PM) / FGA.", "{:.1%}"),
    "fg3a_rate": Metric("3-point attempt rate", "Share of his shots that are 3-pointers.", "{:.0%}"),
    "ft_rate": Metric("Free-throw rate", "Free-throw attempts per field-goal attempt.", "{:.2f}"),
    # Usage and creation
    "usg": Metric("Usage", "Share of team plays he finishes with a shot, free-throw trip or turnover while on the floor.", "{:.1%}"),
    "pts75": Metric("Points per 75 possessions", "Points per 75 possessions he is on the floor.", "{:.1f}"),
    "ast75": Metric("Assists per 75 possessions", "Assists per 75 possessions he is on the floor.", "{:.1f}"),
    "ast_pct": Metric("Assist rate", "Share of teammates' made shots he assisted while on the floor.", "{:.1%}"),
    "tov_pct": Metric("Turnover rate", "Turnovers per play used (FGA + 0.44 x FTA + TOV).", "{:.1%}", False),
    "ast_tov": Metric("Assists per turnover", "Assists divided by turnovers.", "{:.2f}"),
    "unassisted_share": Metric("Self-created makes", "Share of his made shots that were not assisted.", "{:.0%}"),
    "fga75": Metric("Shots per 75 possessions", "Field-goal attempts per 75 possessions he is on the floor.", "{:.1f}"),
    "rim_ast75": Metric("Rim assists per 75", "Assists on made shots at the rim (0-4 ft) per 75 possessions.", "{:.2f}"),
    # Rebounding and defense
    "orb_pct": Metric("Offensive rebound rate", "Share of available offensive rebounds he grabs while on the floor.", "{:.1%}"),
    "oreb_own_share": Metric("Own-miss offensive rebounds", "Share of his offensive rebounds that came off his own missed shot (vs. a teammate's miss).", "{:.0%}"),
    "drb_pct": Metric("Defensive rebound rate", "Share of available defensive rebounds he grabs while on the floor.", "{:.1%}"),
    "stl_pct": Metric("Steal rate", "Steals per opponent possession while he is on the floor.", "{:.1%}"),
    "blk_pct": Metric("Block rate", "Share of opponent 2-point attempts he blocks while on the floor.", "{:.1%}"),
    "pf75": Metric("Fouls per 75 possessions", "Personal fouls (not technicals) per 75 possessions.", "{:.1f}", False),
    "charges75": Metric("Charges drawn per 75", "Offensive charges drawn per 75 possessions.", "{:.2f}"),
    # Volume
    "minutes": Metric("Minutes", "Minutes on the floor in the selected games and filters.", "{:,.0f}"),
    "poss_on": Metric("Possessions", "Possessions on the floor (offense + defense) in the selected games and filters.", "{:,.0f}"),
}


def _div(a, b):
    """Elementwise a / b with NaN where b is 0."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def compute_rates(on: pd.DataFrame, off: pd.DataFrame | None = None, league_ts: float | None = None,
                  share_vs_starters: pd.Series | None = None) -> pd.DataFrame:
    """Turn summed counts into rates.

    ``on`` and ``off`` are summed counts with the same index (one row per player or per split). ``league_ts`` is the
    season's league-average TS%. ``share_vs_starters`` is the share of on-court seconds vs. 3+ opposing starters.
    """
    r = pd.DataFrame(index=on.index)
    poss75 = (on["poss_o"] + on["poss_d"]) / 2 / 75
    r["minutes"] = on["seconds"] / 60
    r["poss_on"] = on["poss_o"] + on["poss_d"]
    r["ortg_on"] = 100 * _div(on["pts_for"], on["poss_o"])
    r["drtg_on"] = 100 * _div(on["pts_against"], on["poss_d"])
    r["net_on"] = r["ortg_on"] - r["drtg_on"]
    if off is not None:
        off = off.reindex(on.index).fillna(0)
        r["poss_off"] = off["poss_o"] + off["poss_d"]
        ortg_off = 100 * _div(off["pts_for"], off["poss_o"])
        drtg_off = 100 * _div(off["pts_against"], off["poss_d"])
        r["off_onoff"] = r["ortg_on"] - ortg_off
        r["def_onoff"] = drtg_off - r["drtg_on"]
        r["net_onoff"] = r["off_onoff"] + r["def_onoff"]
    if share_vs_starters is not None:
        r["share_vs_starters"] = share_vs_starters.reindex(on.index)

    shots = on["fga"] + 0.44 * on["fta"]
    r["ts"] = _div(on["pts"], 2 * shots)
    if league_ts is not None:
        r["rts"] = r["ts"] - league_ts
    r["efg"] = _div(on["fgm"] + 0.5 * on["fg3m"], on["fga"])
    r["fg3a_rate"] = _div(on["fg3a"], on["fga"])
    r["ft_rate"] = _div(on["fta"], on["fga"])
    r["usg"] = _div(shots + on["tov"], on["t_fga"] + 0.44 * on["t_fta"] + on["t_tov"])
    r["pts75"] = _div(on["pts"], poss75)
    r["ast75"] = _div(on["ast"], poss75)
    r["ast_pct"] = _div(on["ast"], on["t_fgm"] - on["fgm"])
    r["tov_pct"] = _div(on["tov"], shots + on["tov"])
    r["ast_tov"] = _div(on["ast"], on["tov"])
    r["unassisted_share"] = 1 - _div(on["assisted_fgm"], on["fgm"])
    r["fga75"] = _div(on["fga"], poss75)
    if "rim_ast" in on:
        r["rim_ast75"] = _div(on["rim_ast"], poss75)
        r["oreb_own_share"] = _div(on["oreb_own"], on["oreb"])
    r["orb_pct"] = _div(on["oreb"], on["t_oreb"] + on["o_dreb"])
    r["drb_pct"] = _div(on["dreb"], on["t_dreb"] + on["o_oreb"])
    r["stl_pct"] = _div(on["stl"], on["poss_d"])
    r["blk_pct"] = _div(on["blk"], on["o_fga"] - on["o_3pa"])
    r["pf75"] = _div(on["pf"], poss75)
    r["charges75"] = _div(on["charges_drawn"], poss75)
    for z in ZONES:
        pts_per_make = 3 if z.endswith("_3") else 2
        r[f"{z}_fg"] = _div(on[f"{z}_fgm"], on[f"{z}_fga"])
        r[f"{z}_pps"] = _div(pts_per_make * on[f"{z}_fgm"], on[f"{z}_fga"])
        r[f"{z}_share"] = _div(on[f"{z}_fga"], on["fga"])
        r[f"{z}_fga"] = on[f"{z}_fga"]
    return r


def league_ts(on_counts: pd.DataFrame) -> float:
    """League-average TS% from summed counts of every player (one season)."""
    return float(on_counts["pts"].sum() / (2 * (on_counts["fga"].sum() + 0.44 * on_counts["fta"].sum())))


def percentile(values: pd.Series, peers: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Percentile (0-100) of each value within a peer distribution; NaN stays NaN."""
    p = peers.dropna().to_numpy()
    if len(p) == 0:
        return pd.Series(np.nan, index=values.index)
    pct = values.apply(lambda v: np.nan if pd.isna(v) else 100 * (np.sum(p < v) + 0.5 * np.sum(p == v)) / len(p))
    return pct if higher_is_better else 100 - pct
