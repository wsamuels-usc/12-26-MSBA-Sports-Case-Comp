"""Idea: Playoff translation of regular-season bench value.
(a) does the RS recent-level rating predict playoff lineup-adjusted impact as well for bench players as for starters?
(b) is 'playoff riser' (playoff impact minus RS rating) a repeatable trait?
(c) playoff minutes retention: who keeps his minutes when rotations shrink, and does RS rating / coach trust predict it?"""
import os
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
P = pd.read_pickle(f"{W}/analyst/cache/ps.pkl")
PO = pd.concat([pd.read_pickle(f"{W}/analyst/cache/po_pg_{s}.pkl") for s in SEASONS])
PG = pd.concat([pd.read_pickle(f"{W}/analyst/cache/po_games_{s}.pkl") for s in SEASONS])
# team playoff games
tg = pd.concat([PG[["season", "game_id", "ht"]].rename(columns={"ht": "team"}), PG[["season", "game_id", "at"]].rename(columns={"at": "team"})])
team_games = tg.groupby(["season", "team"]).game_id.nunique().rename("team_po_games")
po = PO.groupby(["season", "player"]).agg(po_games=("game_id", "nunique"), po_min=("dur", lambda x: x.sum() / 60), po_poss=("poss", "sum"),
                                         po_resid=("resid", "sum"), po_marg=("marg", "sum"), po_exp=("exp", "sum"), po_starts=("starter", "sum")).reset_index()
po["po_resid100"] = po.po_resid / po.po_poss * 100
# RS bench players: started < 25% of RS games, >= 500 RS bench minutes
P["role"] = np.where(P.start_share < 0.25, "bench", np.where(P.start_share > 0.75, "starter", "mixed"))
X = P.merge(team_games.reset_index().rename(columns={"team": "team_last"}), on=["season", "team_last"], how="inner")  # team made playoffs
X = X.merge(po, on=["season", "player"], how="left")
for c in ["po_games", "po_min", "po_poss", "po_resid"]: X[c] = X[c].fillna(0)
X["rs_mpg"] = X.min_all / X.games
X["po_mpg"] = X.po_min / X.team_po_games  # DNPs count as 0
X["retention"] = X.po_mpg / X.rs_mpg
res = {}


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))


def wslope(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return np.average((x - mx) * (y - my), weights=w) / np.average((x - mx) ** 2, weights=w)


out = []
for role in ["bench", "starter"]:
    E = X[(X.role == role) & (X.min_all >= 500) & (X.po_poss >= 100)]
    # benchmark: same rating predicting the NEXT regular season's residual (out-of-sample) for the same role group
    nxt = P[["player", "season", "resid_all", "poss_all"]].copy(); nxt["season"] = nxt.season.map(lambda s: SEASONS[SEASONS.index(s) - 1] if s != SEASONS[0] else None)
    N = P[(P.role == role) & (P.min_all >= 500)].merge(nxt.dropna(), on=["player", "season"], suffixes=("", "_n"))
    N = N[N.poss_all_n >= 500]
    out.append({"group": f"RS {role}s", "n": len(E), "playoff_poss_median": int(E.po_poss.median()),
                "r_rating_vs_playoff_impact": round(wcorr(E.rating, E.po_resid100, E.po_poss), 3),
                "slope_playoff_on_rating": round(wslope(E.rating, E.po_resid100, E.po_poss), 2),
                "r_raw_RS_net_vs_playoff_impact": round(wcorr(E.rawnet_bench.fillna(E.rawnet_start) if role == "bench" else E.rawnet_start, E.po_resid100, E.po_poss), 3),
                "mean_playoff_impact_minus_rating": round(np.average(E.po_resid100 - E.rating, weights=E.po_poss), 2),
                "benchmark_r_rating_vs_next_RS": round(wcorr(N.rating, N.resid_all_n, N.poss_all_n), 3),
                "benchmark_slope_next_RS": round(wslope(N.rating, N.resid_all_n, N.poss_all_n), 2)})
T1 = pd.DataFrame(out); print(T1.to_string(index=False)); res["translation"] = T1.to_dict("records")
# placebo-equivalent: shrink sample to similar possessions? report the RS benchmark already uses full seasons.
# (b) playoff riser repeatability
B = X[(X.role == "bench") & (X.po_poss >= 100)].copy(); B["riser"] = B.po_resid100 - B.rating
r, n, J = yoy(B, "riser")
# consecutive playoff appearances only; also any-gap pairing
B2 = B.sort_values("season"); B2["k"] = B2.groupby("player").cumcount()
K = B2.merge(B2.assign(k=B2.k - 1), on=["player", "k"], suffixes=("", "_n"))
print("riser yoy consecutive seasons r=%.3f n=%d; next appearance r=%.3f n=%d" % (r, n, K.riser.corr(K.riser_n), len(K)))
res["riser_repeat"] = {"r_consecutive": round(r, 3), "n": n, "r_next_appearance": round(K.riser.corr(K.riser_n), 3), "n2": len(K)}
# (c) minutes retention for RS bench players (>=500 RS min, team made playoffs)
R = X[(X.role == "bench") & (X.min_all >= 500)].copy()
R["ret_clip"] = R.retention.clip(0, 2.5)
print("bench players on playoff teams:", len(R), "median retention", round(R.ret_clip.median(), 2), "share falling out of rotation (<5 mpg):", round((R.po_mpg < 5).mean(), 3))
cr = {"rating": R.rating.corr(R.ret_clip), "crunch_share": R.crunch_share.corr(R.ret_clip), "rs_mpg": R.rs_mpg.corr(R.ret_clip),
      "rawnet_bench": R.rawnet_bench.corr(R.ret_clip), "opp_starters": R.opp_starters.corr(R.ret_clip)}
print("corr with retention:", {k: round(v, 3) for k, v in cr.items()})
import numpy.linalg as la
Z = R.dropna(subset=["rating", "crunch_share", "rs_mpg", "ret_clip"])
Xm = np.column_stack([np.ones(len(Z)), (Z.rating - Z.rating.mean()) / Z.rating.std(), (Z.crunch_share - Z.crunch_share.mean()) / Z.crunch_share.std(), (Z.rs_mpg - Z.rs_mpg.mean()) / Z.rs_mpg.std()])
b = la.lstsq(Xm, Z.ret_clip.values, rcond=None)[0]; pred = Xm @ b; r2 = 1 - ((Z.ret_clip - pred) ** 2).sum() / ((Z.ret_clip - Z.ret_clip.mean()) ** 2).sum()
print("retention ~ std(rating)+std(crunch)+std(rs_mpg): coefs", b.round(3), "R2", round(r2, 3))
r_ret, n_ret, _ = yoy(R, "ret_clip")
print("retention yoy r=%.3f n=%d" % (r_ret, n_ret))
# buckets of retention by rating tier (plain-language table)
R["tier"] = pd.cut(R.rating, [-99, -1, 0, 1, 99], labels=["below -1", "-1 to 0", "0 to +1", "above +1"])
R["trust_tier"] = pd.qcut(R.crunch_share, 3, labels=["low trust", "mid trust", "high trust"])
tb = R.groupby("tier", observed=True).agg(n=("player", "size"), median_retention=("ret_clip", "median"), out_of_rotation=("po_mpg", lambda x: (x < 5).mean())).round(3)
tt = R.groupby("trust_tier", observed=True).agg(n=("player", "size"), median_retention=("ret_clip", "median"), out_of_rotation=("po_mpg", lambda x: (x < 5).mean())).round(3)
print(tb.to_string()); print(tt.to_string())
# does retained playoff minutes go to players who then deliver? impact of kept vs. dropped can't be measured for dropped (no minutes).
res["retention"] = {"n": len(R), "median": round(R.ret_clip.median(), 3), "out_of_rotation_share": round((R.po_mpg < 5).mean(), 3),
                    "corr": {k: round(v, 3) for k, v in cr.items()}, "std_coefs_int_rating_crunch_mpg": b.round(3).tolist(), "r2": round(r2, 3),
                    "yoy_r": round(r_ret, 3), "yoy_n": n_ret, "by_rating_tier": tb.reset_index().astype({"tier": str}).to_dict("records"),
                    "by_trust_tier": tt.reset_index().astype({"trust_tier": str}).to_dict("records")}
json.dump(res, open(f"{W}/analyst/res_playoffs.json", "w"), indent=1, default=float)
X.to_pickle(f"{W}/analyst/cache/playoff_x.pkl")
