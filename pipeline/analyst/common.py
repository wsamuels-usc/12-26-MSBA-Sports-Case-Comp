"""Shared helpers for the Bench Analyst.
long_table(season_key, kind): one row per (segment, player) with team-perspective margin and an
expected margin from the OTHER nine players' prior-season recent-level ratings -> residual.
"""
import pickle, os, numpy as np, pandas as pd
W = os.environ.get("BENCH_WORK", ".")
H = ["h1", "h2", "h3", "h4", "h5"]; A = ["a1", "a2", "a3", "a4", "a5"]
SEASONS = [f"{y}-{str(y+1)[2:]}" for y in range(2014, 2026)]
RSD = pickle.load(open(f"{W}/out/season_ratings_with_sd.pkl", "rb"))
UNRATED = -1.0  # per-100 value for players with no prior rating (rookies / newcomers)


def prior_ratings(season):
    """Recent-level ratings known BEFORE this season (previous season's season+5 prior fit).
    For the first season we fall back to that season's own fit (small leakage, noted in log)."""
    i = SEASONS.index(season)
    return RSD[SEASONS[i - 1]] if i > 0 else RSD[season]


def load(season, kind="rs"):
    y = season[:4]
    p = f"{W}/seasons/{y}.pkl" if kind == "rs" else f"{W}/analyst/playoff_seasons/{y}.pkl"
    return pickle.load(open(p, "rb"))


def long_table(season, kind="rs", ratings=None):
    d = load(season, kind); seg, starters = d["seg"], d["starters"]
    rat = prior_ratings(season) if ratings is None else ratings
    O = rat.o.to_dict(); D = rat.d.to_dict()
    o_ = lambda c: seg[c].map(O).fillna(UNRATED / 2).values
    d_ = lambda c: seg[c].map(D).fillna(UNRATED / 2).values
    Oh = sum(o_(c) for c in H); Dh = sum(d_(c) for c in H); Oa = sum(o_(c) for c in A); Da = sum(d_(c) for c in A)
    nst = {}
    for side, cols in (("h", H), ("a", A)):
        nst[side] = sum(np.array([p in starters.get((g, side), ()) for g, p in zip(seg.game_id, seg[c])]) for c in cols)
    parts = []
    for side, cols, sg in (("h", H, 1), ("a", A, -1)):
        op = (seg.ph if sg == 1 else seg.pa).values; dp = (seg.pa if sg == 1 else seg.ph).values
        pf = (seg.dh if sg == 1 else seg.da).values; pa = (seg.da if sg == 1 else seg.dh).values
        To, Td, Uo, Ud = (Oh, Dh, Oa, Da) if sg == 1 else (Oa, Da, Oh, Dh)
        exp_all = op * (To - Ud) / 100 - dp * (Uo - Td) / 100
        team = (seg.ht if sg == 1 else seg["at"]).values
        for c in cols:
            pl = seg[c].values
            oi = pd.Series(pl).map(O).fillna(UNRATED / 2).values; di = pd.Series(pl).map(D).fillna(UNRATED / 2).values
            parts.append(pd.DataFrame({
                "seg": seg.index.values, "game_id": seg.game_id.values, "period": seg.period.values, "g0": seg.g0.values,
                "side": side, "team": team, "player": pl, "state": seg.state.values, "lead0": sg * seg.m0.values,
                "dur": seg.dur.values, "pf": pf, "pa": pa, "op": op, "dp": dp,
                "exp_oth": exp_all - (op * oi + dp * di) / 100,
                "opp_st": nst["a" if sg == 1 else "h"], "own_st": nst[side]}))
    L = pd.concat(parts, ignore_index=True)
    L["starter"] = [p in starters.get((g, s), ()) for g, s, p in zip(L.game_id, L.side, L.player)]
    L["marg"] = L.pf - L.pa; L["resid"] = L.marg - L.exp_oth; L["poss"] = (L.op + L.dp) / 2
    L["season"] = season
    return L, d


def per100(df, col="resid"):
    p = df.poss.sum()
    return np.nan if p <= 0 else df[col].sum() / p * 100


def yoy(df, metric, key="player", min_col=None, min_val=None):
    """year-over-year correlation of a per-player-season metric (consecutive seasons)."""
    E = df.dropna(subset=[metric]).copy()
    if min_col: E = E[E[min_col] >= min_val]
    E["si"] = E.season.map(SEASONS.index)
    J = E.merge(E.assign(si=E.si - 1), on=[key, "si"], suffixes=("", "_next"))
    return J[metric].corr(J[metric + "_next"]), len(J), J
