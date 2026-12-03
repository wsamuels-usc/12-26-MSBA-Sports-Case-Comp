"""Three 'situational split' ideas tested the same way:
  FT  : foul-trouble entries (replacing a starter who sat right after his 2nd foul in Q1 / 3rd in Q2) vs. his other bench minutes
  VS  : vs. 3+ opposing starters vs. vs. bench-heavy units (bench games only)
  EL  : minutes elasticity, games where a regular teammate (team top-5 by minutes, i.e. a usual starter) is OUT vs. normal games (absence-driven, so
        the extra minutes are not caused by his own play)
All impacts are lineup-adjusted residuals per 100 possessions (margin minus what the other nine players' prior ratings expect).
Tests: league-average gap, year-over-year r of the gap (players with enough possessions in both halves of the split),
split-half reliability over all seasons pooled (odd vs even games), and whether the gap predicts next season's gap."""
import os
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
PG = pd.concat([pd.read_pickle(f"{W}/analyst/cache/pg_{s}.pkl") for s in SEASONS], ignore_index=True)
FT = pd.concat([pd.read_pickle(f"{W}/analyst/cache/ft_{s}.pkl") for s in SEASONS], ignore_index=True)
B = PG[~PG.starter].copy()
# ---- foul-trouble split: subtract FT possessions from the bench game totals
ftg = FT.groupby(["season", "player", "game_id"])[["poss", "resid"]].sum().rename(columns={"poss": "ft_poss", "resid": "ft_resid"})
B = B.join(ftg, on=["season", "player", "game_id"]); B[["ft_poss", "ft_resid"]] = B[["ft_poss", "ft_resid"]].fillna(0)
B["nf_poss"] = B.poss - B.ft_poss; B["nf_resid"] = B.resid - B.ft_resid
# ---- elasticity: absence of a regular teammate
abs_rows = []
for s, G in PG.groupby("season"):
    tm = G.groupby(["team", "player"]).dur.sum().reset_index()
    top = tm.sort_values("dur", ascending=False).groupby("team").head(5)
    games = G.groupby("team").game_id.unique()
    span = G.groupby(["team", "player"]).game_id.agg(["min", "max"])
    played = set(zip(G.team, G.player, G.game_id))
    for r in top.itertuples():
        lo, hi = span.loc[(r.team, r.player)]
        for gid in games[r.team]:
            if lo <= gid <= hi and (r.team, r.player, gid) not in played:
                abs_rows.append((s, r.team, gid, r.player))
AB = pd.DataFrame(abs_rows, columns=["season", "team", "game_id", "absent"])
absent_by_game = AB.groupby(["season", "team", "game_id"]).absent.apply(set)
B["absent_set"] = [absent_by_game.get((s, t, g), set()) for s, t, g in zip(B.season, B.team, B.game_id)]
B["reg_out"] = [len(a - {p}) > 0 for a, p in zip(B.absent_set, B.player)]
B["min"] = B.dur / 60
print("bench mpg normal vs regular-out:", B[~B.reg_out]["min"].mean().round(2), B[B.reg_out]["min"].mean().round(2), " share of bench games with a regular out:", B.reg_out.mean().round(3))
B["odd"] = B.game_id.str[-1].astype(int) % 2


def split_table(B, a_poss, a_res, b_poss, b_res, keys):
    g = B.groupby(keys)
    t = pd.DataFrame({"pa": g[a_poss].sum(), "ra": g[a_res].sum(), "pb": g[b_poss].sum(), "rb": g[b_res].sum()})
    t["ia"] = t.ra / t.pa * 100; t["ib"] = t.rb / t.pb * 100; t["gap"] = t.ia - t.ib
    return t


SPEC = {"FT": ("ft_poss", "ft_resid", "nf_poss", "nf_resid", 60, None),
        "VS": ("poss_opp3", "resid_opp3", "poss_opp2", "resid_opp2", 300, None)}
B["el_poss_out"] = B.poss.where(B.reg_out, 0); B["el_res_out"] = B.resid.where(B.reg_out, 0)
B["el_poss_norm"] = B.poss.where(~B.reg_out, 0); B["el_res_norm"] = B.resid.where(~B.reg_out, 0)
SPEC["EL"] = ("el_poss_out", "el_res_out", "el_poss_norm", "el_res_norm", 300, None)
res = {}
for k, (ap, ar, bp, br, mn, _) in SPEC.items():
    lg = (B[ar].sum() / B[ap].sum() * 100, B[br].sum() / B[bp].sum() * 100)
    T = split_table(B, ap, ar, bp, br, ["player", "season"]).reset_index()
    E = T[(T.pa >= mn) & (T.pb >= 300)]
    r, n, J = yoy(E, "gap")
    r_a, n_a, _ = yoy(E, "ia")
    # does the 'a' situation impact predict next year's 'a' impact better from the gap or from overall bench impact?
    J2 = J.copy(); J2["overall"] = (J2.ra + J2.rb) / (J2.pa + J2.pb) * 100
    pred_overall = J2.overall.corr(J2.ia_next); pred_sit = J2.ia.corr(J2.ia_next)
    # split-half reliability, all seasons pooled, players with >= 4*mn possessions in situation a
    S = split_table(B, ap, ar, bp, br, ["player", "odd"]).unstack("odd")
    ok = (S[("pa", 0)] >= 2 * mn) & (S[("pa", 1)] >= 2 * mn) & (S[("pb", 0)] >= 600) & (S[("pb", 1)] >= 600)
    sh = S[ok][("gap", 0)].corr(S[ok][("gap", 1)]); sh_a = S[ok][("ia", 0)].corr(S[ok][("ia", 1)])
    noise = np.sqrt((1.3 ** 2) * 100 * 100 / E.pa.median() + (1.3 ** 2) * 100 * 100 / E.pb.median())  # rough per-100 noise SD of the gap
    res[k] = {"league_impact_situation": round(lg[0], 2), "league_impact_other": round(lg[1], 2), "player_seasons": len(E), "median_poss_situation": int(E.pa.median()),
              "gap_sd_observed": round(E.gap.std(), 2), "gap_sd_pure_noise_approx": round(noise, 2),
              "gap_yoy_r": round(r, 3), "pairs": n, "situation_impact_yoy_r": round(r_a, 3),
              "next_situation_impact_r_from_situation": round(pred_sit, 3), "next_situation_impact_r_from_overall_bench": round(pred_overall, 3),
              "gap_split_half_r_pooled": round(sh, 3), "situation_split_half_r": round(sh_a, 3), "split_half_players": int(ok.sum())}
    print(k, json.dumps(res[k]))
# mean bench minutes when a regular is out vs not, per player (does the extra opportunity materialize?)
res["EL"]["bench_mpg_normal"] = round(B[~B.reg_out]["min"].mean(), 2); res["EL"]["bench_mpg_regular_out"] = round(B[B.reg_out]["min"].mean(), 2)
json.dump(res, open(f"{W}/analyst/res_splits.json", "w"), indent=1, default=float)
