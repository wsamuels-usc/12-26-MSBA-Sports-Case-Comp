"""Idea: How much does bench strength explain team success after controlling for starters?
Each team-season: bench points/game = sum over bench players' minutes (in games they came off the bench) of
PRESEASON rating (prior-season recent level) x possessions/100, per game; starters likewise.
Outcome: team point margin per game and win%. Also the same with in-season ratings (descriptive)."""
import os
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
rows = []
for s in SEASONS:
    pg = pd.read_pickle(f"{W}/analyst/cache/pg_{s}.pkl")
    d = load(s); G = d["games"]
    pr = prior_ratings(s).net; cur = RSD[s].net
    pg["r_pre"] = pg.player.map(pr).fillna(UNRATED); pg["r_cur"] = pg.player.map(cur).fillna(UNRATED)
    pg["c_pre"] = pg.r_pre * pg.poss / 100; pg["c_cur"] = pg.r_cur * pg.poss / 100
    t = pg.groupby(["team", "starter"]).agg(c_pre=("c_pre", "sum"), c_cur=("c_cur", "sum"), poss=("poss", "sum"), dur=("dur", "sum")).unstack("starter")
    ng = pg.groupby("team").game_id.nunique()
    T = pd.DataFrame({"season": s, "games": ng,
                      "bench_pre": t[("c_pre", False)] / ng, "start_pre": t[("c_pre", True)] / ng,
                      "bench_cur": t[("c_cur", False)] / ng, "start_cur": t[("c_cur", True)] / ng,
                      "bench_min_share": t[("dur", False)] / (t[("dur", False)] + t[("dur", True)])})
    hm = G.hs - G.as_
    mg = pd.concat([pd.DataFrame({"team": G.ht, "m": hm, "w": (hm > 0).astype(int)}), pd.DataFrame({"team": G["at"], "m": -hm, "w": (hm < 0).astype(int)})])
    T["margin"] = mg.groupby("team").m.mean(); T["win_pct"] = mg.groupby("team").w.mean()
    rows.append(T.reset_index().rename(columns={"index": "team"}))
T = pd.concat(rows, ignore_index=True)


def ols(y, cols):
    X = np.column_stack([np.ones(len(T))] + [T[c].values for c in cols]); b, *_ = np.linalg.lstsq(X, T[y].values, rcond=None)
    e = T[y].values - X @ b; r2 = 1 - (e ** 2).sum() / ((T[y] - T[y].mean()) ** 2).sum()
    cov = np.linalg.inv(X.T @ X) * (e ** 2).sum() / (len(T) - X.shape[1]); return b, np.sqrt(np.diag(cov)), r2


res = {}
for kind in ["pre", "cur"]:
    for y in ["margin", "win_pct"]:
        b0, _, r2s = ols(y, [f"start_{kind}"]); b, se, r2 = ols(y, [f"start_{kind}", f"bench_{kind}"])
        res[f"{y}_{kind}"] = {"r2_starters_only": round(r2s, 3), "r2_with_bench": round(r2, 3), "coef_start": round(b[1], 3), "se_start": round(se[1], 3),
                              "coef_bench": round(b[2], 3), "se_bench": round(se[2], 3)}
print(json.dumps(res, indent=1))
print("SD across team-seasons (pts/game): starters pre %.2f bench pre %.2f | cur starters %.2f bench %.2f" % (T.start_pre.std(), T.bench_pre.std(), T.start_cur.std(), T.bench_cur.std()))
print("corr(start_pre, bench_pre) =", round(T.start_pre.corr(T.bench_pre), 3))
# year-over-year of team bench strength (in-season ratings)
T["si"] = T.season.map(SEASONS.index); K = T.merge(T.assign(si=T.si - 1), on=["team", "si"], suffixes=("", "_n"))
print("team bench strength yoy r =", round(K.bench_cur.corr(K.bench_cur_n), 3), " starters yoy r =", round(K.start_cur.corr(K.start_cur_n), 3))
res["sd"] = {"start_pre": round(T.start_pre.std(), 2), "bench_pre": round(T.bench_pre.std(), 2), "start_cur": round(T.start_cur.std(), 2), "bench_cur": round(T.bench_cur.std(), 2)}
res["yoy"] = {"bench": round(K.bench_cur.corr(K.bench_cur_n), 3), "start": round(K.start_cur.corr(K.start_cur_n), 3)}
res["corr_start_bench_pre"] = round(T.start_pre.corr(T.bench_pre), 3)
# wins per point of margin
bw = np.polyfit(T.margin, T.win_pct * 82, 1)[0]; res["wins_per_point_margin"] = round(bw, 2); print("wins per +1 pt/game margin:", round(bw, 2))
json.dump(res, open(f"{W}/analyst/res_team_bench.json", "w"), indent=1, default=float)
T.to_pickle(f"{W}/analyst/cache/team_bench.pkl")
