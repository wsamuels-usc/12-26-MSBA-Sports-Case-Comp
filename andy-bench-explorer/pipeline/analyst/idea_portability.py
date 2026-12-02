"""Idea: Does a bench player's value carry over when he (a) is promoted to starter or (b) changes teams?
Predictor: recent-level rating at end of season t (season t + 5 prior, 0.75/yr) vs raw bench on-court net at t.
Outcome: season t+1 lineup-adjusted impact (margin minus what the other nine players' prior ratings expect), per 100 poss.
Out-of-sample: outcome residuals use ratings from season t for the other nine players; the player's own rating is never used."""
import os
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
P = pd.read_pickle(f"{W}/analyst/cache/ps.pkl")
P["si"] = P.season.map(SEASONS.index)
N = P.assign(si=P.si - 1)[["player", "si", "season", "start_share", "team_main", "resid_all", "poss_all", "min_all", "rawnet_start", "resid_start", "min_start"]]
J = P.merge(N, on=["player", "si"], suffixes=("", "_n"))
J = J[(J.start_share < 0.25) & (J.min_bench >= 500) & (J.poss_all_n >= 500)].copy()
J["moved_team"] = J.team_main != J.team_main_n
J["group"] = np.select([(J.start_share_n > 0.6) & ~J.moved_team, (J.start_share_n > 0.6) & J.moved_team, (J.start_share_n < 0.25) & J.moved_team, (J.start_share_n < 0.25) & ~J.moved_team],
                       ["promoted, same team", "promoted, new team", "bench, new team", "bench, same team (baseline)"], "other")


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))


def wslope(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w); return np.average((x - mx) * (y - my), weights=w) / np.average((x - mx) ** 2, weights=w)


rng = np.random.default_rng(11); rows = []
for gname, E in list(J.groupby("group")) + [("ALL promoted", J[J.start_share_n > 0.6]), ("ALL moved team", J[J.moved_team])]:
    if gname == "other": continue
    E = E.reset_index(drop=True)
    w = E.poss_all_n
    bs = []
    for _ in range(500):
        S = E.iloc[rng.integers(0, len(E), len(E))]
        bs.append((wslope(S.rating, S.resid_all_n, S.poss_all_n), np.average(S.resid_all_n - S.rating, weights=S.poss_all_n)))
    bs = np.array(bs)
    rows.append({"group": gname, "n": len(E), "r_rating": round(wcorr(E.rating, E.resid_all_n, w), 3), "r_raw_bench_net": round(wcorr(E.rawnet_bench, E.resid_all_n, w), 3),
                 "slope_rating": round(wslope(E.rating, E.resid_all_n, w), 2), "slope_ci90": np.percentile(bs[:, 0], [5, 95]).round(2).tolist(),
                 "avg_next_minus_rating": round(np.average(E.resid_all_n - E.rating, weights=w), 2), "gap_ci90": np.percentile(bs[:, 1], [5, 95]).round(2).tolist(),
                 "avg_raw_bench_net": round(np.average(E.rawnet_bench, weights=w), 2), "avg_next_impact": round(np.average(E.resid_all_n, weights=w), 2)})
T = pd.DataFrame(rows); print(T.to_string(index=False))
# who got promoted? check selection: promoted players' prior rating vs. baseline
print(J.groupby("group")[["rating", "rawnet_bench", "crunch_share", "opp_starters"]].mean().round(2))
# raw-vs-adjusted: for promoted players, raw bench net next-season raw starter net
Pm = J[(J.start_share_n > 0.6) & J.rawnet_start_n.notna()]
print("promoted: raw bench net t =", round(Pm.rawnet_bench.mean(), 2), " raw starter net t+1 =", round(Pm.rawnet_start_n.mean(), 2), " rating t =", round(Pm.rating.mean(), 2),
      " adj impact t+1 =", round(Pm.resid_all_n.mean(), 2))
json.dump({"table": T.to_dict("records"), "promoted_raw_vs_adj": {"raw_bench_t": round(Pm.rawnet_bench.mean(), 2), "raw_start_t1": round(Pm.rawnet_start_n.mean(), 2),
           "rating_t": round(Pm.rating.mean(), 2), "adj_t1": round(Pm.resid_all_n.mean(), 2), "n": len(Pm)}},
          open(f"{W}/analyst/res_portability.json", "w"), indent=1, default=float)
J.to_pickle(f"{W}/analyst/cache/portability_j.pkl")
