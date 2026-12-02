"""Phase 4b: replacement level, LBV (the headline metric), situational splits and the one-line verdict (SPEC 2, 3).

**LBV (Leverage-Weighted Bench Value)**, in points over a replacement player for the season:

    LBV = [ (o - repl_o) x L_o + (d - repl_d) x L_d ] / 100

``o``, ``d`` = the player's overall offense / defense RAPM (per 100 possessions); ``repl_o``, ``repl_d`` = replacement
level; ``L_o``, ``L_d`` = his offensive / defensive possessions **weighted by leverage** (average possession = 1,
garbage time ~0, a tied last minute far above 1), counted only in the games he is judged on: his bench games if he is
bench-eligible, all games otherwise (so starters get a comparable baseline). The range comes from RAPM bootstrap draws.

**Replacement level** [TEAM decide] (``config.REPLACEMENT_TOP_N``): the possession-weighted average RAPM of players
outside each team's top 9 by minutes, i.e. the players a team could find on short notice.

**Situational splits** (SPEC 3 Phase 4): on-court net rating per 100 possessions in each split, shrunk toward the
player's overall on-court net rating: shrunk = (n x split + k x overall) / (n + k), with n = possessions in the split
and k = ``SPLIT_PRIOR_POSS`` (estimated from the data, see :func:`estimate_prior_possessions`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

OFF = [f"off_{i}" for i in range(1, 6)]
DEF = [f"def_{i}" for i in range(1, 6)]

#: Split dimension -> (label, {value: label}). Garbage time is excluded from every split.
SPLITS = {
    "clutch": ("Clutch", {"clutch": "Clutch (last 5:00, within 5)", "not_clutch": "Not clutch"}),
    "leverage": ("Leverage", {"high": "High leverage (top 20%)", "low": "Lower leverage"}),
    "score": ("Score", {"leading": "Leading by 6+", "close": "Within 5", "trailing": "Trailing by 6+"}),
    "opp_def": ("Opponent defense", {"top10": "vs. top-10 defenses", "mid10": "vs. middle-10", "bottom": "vs. bottom-10"}),
    "opp_lineup": ("Opposing starters", {"majority": "vs. 3-5 starters", "mixed": "vs. 1-2 starters", "bench": "vs. all-bench"}),
}
SPLIT_COUNTS = ["poss_o", "poss_d", "pts_for", "pts_against"]


def _units(poss: pd.DataFrame, ctx: pd.DataFrame, pg: pd.DataFrame, tiers: pd.DataFrame) -> pd.DataFrame:
    """One row per (regular-season possession, player on the floor), from that player's team's point of view."""
    p = poss[poss["phase"] == "regular"].merge(ctx, on="poss_id")
    tier = tiers.set_index(["team", "opponent"])["opp_def_tier"]
    parts = []
    for side, team_col, opp_col, other_st in [("off", "offense", "defense", "def_starters"),
                                              ("def", "defense", "offense", "off_starters")]:
        is_off = side == "off"
        base = pd.DataFrame({
            "game_id": p["game_id"].to_numpy(), "team": p[team_col].to_numpy(),
            "poss_o": int(is_off), "poss_d": int(not is_off),
            "pts_for": np.where(is_off, p["off_pts"], p["def_pts"]),
            "pts_against": np.where(is_off, p["def_pts"], p["off_pts"]),
            "lev_o": np.where(is_off, p["leverage"], 0.0), "lev_d": np.where(is_off, 0.0, p["leverage"]),
            "garbage": p["garbage"].to_numpy(), "clutch": p["clutch"].to_numpy(), "high_lev": p["high_lev"].to_numpy(),
            "margin": p[f"{side}_margin"].to_numpy(), "opp_starters": p[other_st].to_numpy(),
            "opp_def": tier.reindex(pd.MultiIndex.from_arrays([p[team_col], p[opp_col]])).to_numpy(),
        })
        for c in (OFF if is_off else DEF):
            parts.append(base.assign(player_id=p[c].to_numpy()))
    u = pd.concat(parts, ignore_index=True)
    st = pg[["game_id", "player_id", "started"]]
    u = u.merge(st, on=["game_id", "player_id"], how="left")
    u["game_role"] = np.where(u["started"].fillna(False).astype(bool), "start", "bench")
    return u


def split_counts(poss, ctx, pg, tiers) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per player-team-game_role: (1) counts for every split value plus 'all' (non-garbage), (2) LBV inputs:
    leverage-weighted possessions ``lev_o``/``lev_d`` over all his possessions (garbage time included; its weight is ~0).

    Kept by game_role so the app can re-select games when the bench-% cutoff slider moves.
    """
    u = _units(poss, ctx, pg, tiers)
    key = ["player_id", "team", "game_role"]
    lbv = u.groupby(key)[["lev_o", "lev_d", "poss_o", "poss_d"]].sum().reset_index()
    ok = u[~u["garbage"]].copy()
    ok["split_all"] = "all"
    ok["split_clutch"] = np.where(ok["clutch"], "clutch", "not_clutch")
    ok["split_leverage"] = np.where(ok["high_lev"], "high", "low")
    ok["split_score"] = np.select([ok["margin"] > config.CLUTCH_MARGIN, ok["margin"] < -config.CLUTCH_MARGIN],
                                  ["leading", "trailing"], default="close")
    ok["split_opp_def"] = ok["opp_def"]
    ok["split_opp_lineup"] = np.select([ok["opp_starters"] >= 3, ok["opp_starters"] >= 1], ["majority", "mixed"],
                                       default="bench")
    out = []
    for dim in ["all"] + list(SPLITS):
        g = ok.groupby(key + [f"split_{dim}"])[SPLIT_COUNTS].sum().reset_index()
        out.append(g.rename(columns={f"split_{dim}": "value"}).assign(split=dim))
    s = pd.concat(out, ignore_index=True)
    s[SPLIT_COUNTS] = s[SPLIT_COUNTS].astype(np.int32)
    return s[key + ["split", "value"] + SPLIT_COUNTS], lbv


def net_rating(c: pd.DataFrame) -> pd.Series:
    """On-court net rating per 100 possessions from summed counts."""
    o = 100 * c["pts_for"] / c["poss_o"].where(c["poss_o"] > 0)
    d = 100 * c["pts_against"] / c["poss_d"].where(c["poss_d"] > 0)
    return o - d


def estimate_prior_possessions(splits: pd.DataFrame, var_ppp: float, min_poss: int = 200) -> dict:
    """Method-of-moments estimate of k for shrinking a split toward the player's overall net rating.

    For each player and split value, the gap g = split net - overall net has variance tau^2 + noise, where noise is
    pure sampling error: 1e4 x var_ppp x (1/n_o + 1/n_d - 1/N_o - 1/N_d) (the split's possessions n are a subset of his
    N overall possessions, so part of the noise is shared) and tau^2 is the real spread of situational differences.
    The shrinkage weight on a split with n possessions (half on each end) is then n / (n + k) with
    k = 4e4 x var_ppp / tau^2. ``var_ppp`` = variance of points per possession. Returns the estimate and its inputs;
    k is None when tau^2 <= 0 (no detectable situational signal).
    """
    key = ["player_id", "team"]
    s = splits.groupby(key + ["split", "value"])[SPLIT_COUNTS].sum().reset_index()
    overall = s[s["split"] == "all"].set_index(key)
    s = s[(s["split"] != "all") & (s["poss_o"] >= min_poss / 2) & (s["poss_d"] >= min_poss / 2)].copy()
    idx = pd.MultiIndex.from_frame(s[key])
    ov = overall.reindex(idx)
    s["gap"] = net_rating(s).to_numpy() - net_rating(ov).to_numpy()
    s["noise"] = 1e4 * var_ppp * (1 / s["poss_o"] + 1 / s["poss_d"]
                                  - 1 / ov["poss_o"].to_numpy() - 1 / ov["poss_d"].to_numpy())
    tau2 = float((s["gap"] ** 2 - s["noise"]).mean())
    k = 4e4 * var_ppp / tau2 if tau2 > 0 else None
    by_dim = s.assign(excess=s["gap"] ** 2 - s["noise"]).groupby("split")["excess"].mean().round(2).to_dict()
    return {"var_ppp": var_ppp, "tau2": tau2, "k": k, "n_splits": int(len(s)),
            "mean_gap_sq": float((s["gap"] ** 2).mean()), "mean_noise": float(s["noise"].mean()), "tau2_by_split": by_dim}


def shrink_splits(c: pd.DataFrame, overall_net: pd.Series, k: float) -> pd.DataFrame:
    """Add ``net_raw`` and ``net_shrunk`` to split counts ``c`` (indexed like ``overall_net``)."""
    c = c.copy()
    c["net_raw"] = net_rating(c)
    n = c["poss_o"] + c["poss_d"]
    ov = overall_net.reindex(c.index)
    c["net_shrunk"] = (n * c["net_raw"].fillna(ov) + k * ov) / (n + k)
    return c


def replacement_level(rapm: pd.DataFrame, roles: pd.DataFrame, top_n: int = config.REPLACEMENT_TOP_N) -> pd.Series:
    """Possession-weighted mean of ``o`` and ``d`` among players outside each team's top ``top_n`` by minutes.

    ``rapm`` holds one row per player (``o``, ``d``); with a ``b`` column (bootstrap draws) the result is per draw.
    """
    r = roles.copy()
    r["rank"] = r.groupby("team")["minutes"].rank(ascending=False, method="first")
    low = r[r["rank"] > top_n][["player_id", "minutes"]]
    m = rapm.merge(low, on="player_id")
    by = ["b"] if "b" in rapm else []
    wavg = lambda g: pd.Series({"o": np.average(g["o"], weights=g["minutes"]), "d": np.average(g["d"], weights=g["minutes"])})
    if by:
        return m.groupby("b")[["o", "d", "minutes"]].apply(wavg)
    return wavg(m)


def judged_rows(df: pd.DataFrame, roles: pd.DataFrame, bench_cutoff: float = config.BENCH_PCT_MIN) -> pd.DataFrame:
    """Keep each player-team's judged games: bench games for bench-eligible players (at ``bench_cutoff``), all games
    otherwise. ``df`` needs player_id, team, game_role. Adds ``group`` ('bench', 'starter', 'other')."""
    r = roles[["player_id", "team", "GP", "MPG", "bench_pct"]].copy()
    enough = (r["GP"] >= config.MIN_GP) & (r["MPG"] >= config.MIN_MPG)
    r["group"] = np.select([enough & (r["bench_pct"] >= bench_cutoff), enough], ["bench", "starter"], default="other")
    d = df.merge(r[["player_id", "team", "group"]], on=["player_id", "team"], how="left")
    d["group"] = d["group"].fillna("other")
    return d[(d["group"] != "bench") | (d["game_role"] == "bench")]


def lbv(lbv_inputs: pd.DataFrame, rapm: pd.DataFrame, repl: pd.Series) -> pd.DataFrame:
    """LBV per player-team from judged LBV inputs (summed over game roles), overall RAPM and replacement level."""
    li = lbv_inputs.groupby(["player_id", "team"])[["lev_o", "lev_d", "poss_o", "poss_d"]].sum()
    x = li.join(rapm.set_index("player_id")[["o", "d", "net"]], on="player_id")
    x["lbv"] = ((x["o"] - repl["o"]) * x["lev_o"] + (x["d"] - repl["d"]) * x["lev_d"]) / 100
    x["over_repl_100"] = x["net"] - (repl["o"] + repl["d"])
    return x


def lbv_interval(lbv_inputs: pd.DataFrame, draws: pd.DataFrame, repl_draws: pd.DataFrame,
                 pct=config.LBV_INTERVAL) -> pd.DataFrame:
    """Percentile range of LBV per player-team across RAPM bootstrap draws."""
    li = lbv_inputs.groupby(["player_id", "team"])[["lev_o", "lev_d"]].sum().reset_index()
    o = draws.pivot(index="b", columns="player_id", values="o")
    d = draws.pivot(index="b", columns="player_id", values="d")
    ro, rd = repl_draws["o"].reindex(o.index).to_numpy()[:, None], repl_draws["d"].reindex(o.index).to_numpy()[:, None]
    po, pd_ = o[li["player_id"]].to_numpy(), d[li["player_id"]].to_numpy()
    vals = ((po - ro) * li["lev_o"].to_numpy() + (pd_ - rd) * li["lev_d"].to_numpy()) / 100
    lo, hi = np.percentile(vals, pct, axis=0)
    return pd.DataFrame({"lbv_lo": lo, "lbv_hi": hi}, index=pd.MultiIndex.from_frame(li[["player_id", "team"]]))


#: Phrases for the verdict's second half, by split value.
VERDICT_PHRASES = {
    ("clutch", "clutch"): "strongest in clutch minutes", ("clutch", "not_clutch"): "fades in clutch minutes",
    ("leverage", "high"): "strongest in high-leverage stretches", ("leverage", "low"): "best in lower-leverage stretches",
    ("score", "close"): "strongest in close games", ("score", "leading"): "best with a lead",
    ("score", "trailing"): "best when chasing a deficit",
    ("opp_def", "top10"): "holds up best against top-10 defenses", ("opp_def", "mid10"): "best against middle-10 defenses",
    ("opp_def", "bottom"): "does most damage against weak defenses",
    ("opp_lineup", "majority"): "holds up against starter-heavy lineups",
    ("opp_lineup", "mixed"): "best against mixed lineups", ("opp_lineup", "bench"): "feasts on all-bench lineups",
}


def verdict(over_repl_100: float, splits: pd.DataFrame, min_poss: int = 4 * config.MIN_POSSESSIONS,
            threshold: float = config.VERDICT_MIN_GAP) -> str:
    """One line per player, e.g. '+3.1 per 100 over replacement; strongest in close games.'

    ``splits``: the player's shrunk splits (columns split, value, net_shrunk, poss_o, poss_d, overall). Picks the split
    value furthest above his overall number with at least ``min_poss`` possessions; if none is ``threshold`` points
    above, says he is consistent.
    """
    head = f"{over_repl_100:+.1f} per 100 over replacement"
    s = splits[(splits["poss_o"] + splits["poss_d"]) >= min_poss]
    if s.empty:
        return head + "."
    gap = s["net_shrunk"] - s["overall"]
    best = s.loc[gap.idxmax()]
    if gap.max() < threshold:
        return head + "; consistent across situations."
    return f"{head}; {VERDICT_PHRASES.get((best['split'], best['value']), 'strongest in ' + best['value'])}."


def player_metrics(roles: pd.DataFrame, overall: pd.DataFrame, splits: pd.DataFrame, lbv_inputs: pd.DataFrame,
                   draws: pd.DataFrame, repl: pd.Series, repl_draws: pd.DataFrame, k: float,
                   rates: pd.DataFrame | None = None, bench_cutoff: float = config.BENCH_PCT_MIN) -> pd.DataFrame:
    """The metrics table: one row per player-team with role info, RAPM, LBV and its range, shrunk situational splits,
    the verdict and (optionally) every rate from ``rates`` (indexed by player_id, team).

    Uses each player's judged games at ``bench_cutoff``, so the app can call it again when the slider moves.
    """
    r = roles.set_index(["player_id", "team"])[["display_name", "GP", "GS", "bench_pct", "MPG", "minutes"]]
    li = judged_rows(lbv_inputs, roles, bench_cutoff)
    g = roles[["player_id", "team", "GP", "MPG", "bench_pct"]].copy()
    enough = (g["GP"] >= config.MIN_GP) & (g["MPG"] >= config.MIN_MPG)
    g["group"] = np.select([enough & (g["bench_pct"] >= bench_cutoff), enough], ["bench", "starter"], default="other")
    out = r.join(g.set_index(["player_id", "team"])["group"])

    x = lbv(li, overall, repl)
    x = x.join(lbv_interval(li, draws, repl_draws))
    out = out.join(x.rename(columns={"o": "rapm_o", "d": "rapm_d", "net": "rapm_net", "poss_o": "judged_poss_o",
                                     "poss_d": "judged_poss_d"}))

    sp = judged_rows(splits, roles, bench_cutoff).groupby(["player_id", "team", "split", "value"])[SPLIT_COUNTS].sum()
    sp = sp.reset_index()
    ov = sp[sp["split"] == "all"].set_index(["player_id", "team"])
    ov_net = net_rating(ov)
    s = sp[sp["split"] != "all"].set_index(["player_id", "team"])
    s = shrink_splits(s, ov_net, k)
    s["overall"] = ov_net.reindex(s.index)
    out["on_net"] = ov_net
    out["on_poss"] = ov["poss_o"] + ov["poss_d"]
    wide = s.reset_index().pivot_table(index=["player_id", "team"], columns=["split", "value"],
                                       values=["net_shrunk", "poss_o", "poss_d"])
    for (stat, dim, val) in wide.columns:
        if stat == "net_shrunk":
            out[f"split_{dim}_{val}"] = wide[(stat, dim, val)]
            out[f"split_{dim}_{val}_poss"] = wide[("poss_o", dim, val)].fillna(0) + wide[("poss_d", dim, val)].fillna(0)
    sres = s.reset_index()
    verdicts = {key: verdict(out.loc[key, "over_repl_100"], grp_df)
                for key, grp_df in sres.groupby(["player_id", "team"]) if key in out.index}
    out["verdict"] = pd.Series(verdicts)
    if rates is not None:
        out = out.join(rates.drop(columns=["minutes"], errors="ignore").add_prefix("rate_"))
    return out.reset_index()
