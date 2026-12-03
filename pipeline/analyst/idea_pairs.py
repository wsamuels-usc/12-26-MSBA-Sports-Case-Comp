"""Idea: bench-starter pairing fit. For every bench player + starter teammate pair, 'fit' = how much better the
team does with both on the floor than the ten players' prior ratings predict (per 100 possessions).
Test: same pair, same team, next season (>=300 shared possessions in both seasons); split-half within season."""
import os
import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
allp = []
for s in SEASONS:
    d = load(s); seg, starters = d["seg"], d["starters"]
    rat = prior_ratings(s); O = rat.o.to_dict(); D = rat.d.to_dict()
    f = lambda c, M: seg[c].map(M).fillna(UNRATED / 2).values
    Oh = sum(f(c, O) for c in H); Dh = sum(f(c, D) for c in H); Oa = sum(f(c, O) for c in A); Da = sum(f(c, D) for c in A)
    exp_h = seg.ph * (Oh - Da) / 100 - seg.pa * (Oa - Dh) / 100
    rh = (seg.dh - seg.da) - exp_h; poss = (seg.ph + seg.pa) / 2
    odd = seg.game_id.str[-1].astype(int) % 2
    for side, cols, sg in (("h", H, 1), ("a", A, -1)):
        team = seg.ht if sg == 1 else seg["at"]
        st = {c: np.array([p in starters.get((g, side), ()) for g, p in zip(seg.game_id, seg[c])]) for c in cols}
        for c1, c2 in itertools.combinations(cols, 2):
            for bc, sc in ((c1, c2), (c2, c1)):
                m = (~st[bc]) & st[sc] & (poss.values > 0)
                allp.append(pd.DataFrame({"season": s, "team": team.values[m], "bench": seg[bc].values[m], "starter": seg[sc].values[m],
                                          "poss": poss.values[m], "res": sg * rh.values[m], "odd": odd.values[m]}))
    print(s, flush=True)
X = pd.concat(allp, ignore_index=True)
T = X.groupby(["season", "team", "bench", "starter"]).agg(poss=("poss", "sum"), res=("res", "sum")).reset_index()
T["fit"] = T.res / T.poss * 100
E = T[T.poss >= 300].copy(); E["si"] = E.season.map(SEASONS.index)
J = E.merge(E.assign(si=E.si - 1), on=["team", "bench", "starter", "si"], suffixes=("", "_n"))
r = J.fit.corr(J.fit_n)
# split-half within season
S = X.groupby(["season", "team", "bench", "starter", "odd"]).agg(poss=("poss", "sum"), res=("res", "sum")).unstack("odd")
ok = (S[("poss", 0)] >= 150) & (S[("poss", 1)] >= 150)
sh = (S[ok][("res", 0)] / S[ok][("poss", 0)]).corr(S[ok][("res", 1)] / S[ok][("poss", 1)])
# Is pair fit just the bench player's own (un-modelled) level? compare to bench player's average fit with all starters
E2 = E.copy(); bavg = T.groupby(["season", "bench"]).apply(lambda g: g.res.sum() / g.poss.sum() * 100, include_groups=False).rename("bench_avg")
E2 = E2.join(bavg, on=["season", "bench"]); E2["fit_rel"] = E2.fit - E2.bench_avg
E2["si"] = E2.season.map(SEASONS.index)
J2 = E2.merge(E2.assign(si=E2.si - 1), on=["team", "bench", "starter", "si"], suffixes=("", "_n"))
res = {"pairs_300": len(E), "yoy_pairs": len(J), "fit_yoy_r": round(r, 3), "split_half_r": round(sh, 3), "split_half_pairs": int(ok.sum()),
       "fit_relative_to_bench_avg_yoy_r": round(J2.fit_rel.corr(J2.fit_rel_n), 3), "fit_sd": round(E.fit.std(), 2), "median_poss": int(E.poss.median())}
print(res); json.dump(res, open(f"{W}/analyst/res_pairs.json", "w"), indent=1, default=float)
