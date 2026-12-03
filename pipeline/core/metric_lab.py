"""Season-by-season bench metrics + year-over-year stability + 'beyond the lineup' entry effect.
Usage: python3 metric_lab.py <seasons_dir> <ratings.pkl> <out_dir>"""
import pickle, glob, os, sys, time, numpy as np, pandas as pd
SD, RP, OD = sys.argv[1:4]; t0 = time.time()
H = ["h1","h2","h3","h4","h5"]; A = ["a1","a2","a3","a4","a5"]
R = pickle.load(open(RP, "rb")); seasons = R["seasons"]
rows_all = []
for s in seasons:
    d = pickle.load(open(os.path.join(SD, s[:4] + ".pkl"), "rb")); seg, starters = d["seg"], d["starters"]
    rat = R["season"][s]; O = rat.o.to_dict(); Dd = rat.d.to_dict()
    for side, cols in (("h", H), ("a", A)):
        seg["nst_" + side] = sum(np.array([p in starters[(g, side)] for g, p in zip(seg.game_id, seg[c])]) for c in cols)
    # expected margin per segment from season ratings (team perspective = home)
    so = lambda cols: sum(seg[c].map(O).fillna(0) for c in cols); sd = lambda cols: sum(seg[c].map(Dd).fillna(0) for c in cols)
    exp_h = seg.ph*(so(H) - sd(A))/100 - seg.pa*(so(A) - sd(H))/100
    parts = []
    for side, cols, sg in (("h", H, 1), ("a", A, -1)):
        base = pd.DataFrame({"seg": seg.index, "game_id": seg.game_id, "period": seg.period, "side": side, "dur": seg.dur,
            "pf": seg.dh if sg == 1 else seg.da, "pa": seg.da if sg == 1 else seg.dh, "op": seg.ph if sg == 1 else seg.pa, "dp": seg.pa if sg == 1 else seg.ph,
            "li_dur": seg.li_dur, "state": seg.state, "psgn": sg*seg.sgn, "opp": seg["nst_a"] if sg == 1 else seg["nst_h"], "exp": sg*exp_h})
        for c in cols:
            b = base.copy(); b["player"] = seg[c].values; parts.append(b)
    pl = pd.concat(parts, ignore_index=True)
    pl["starter"] = [p in starters[(g, x)] for g, x, p in zip(pl.game_id, pl.side, pl.player)]
    team = pl.groupby(["game_id","side"]).agg(dur=("dur","sum"), op=("op","sum"), dp=("dp","sum")) / 5
    pl["cd"] = pl.dur*(pl.state == 0); pl["kd"] = pl.dur*((pl.state <= 2) & (pl.period >= 4))
    tcl = pl.groupby(["game_id","side"])[["cd","kd"]].sum()/5
    B = pl[~pl.starter].sort_values(["player","seg"]).copy()
    new = (B.player != B.player.shift()) | (B.seg != B.seg.shift() + 1) | (B.period != B.period.shift()); B["stint"] = new.cumsum()
    st = B.groupby("stint").agg(player=("player","first"), state=("state","first"), psgn=("psgn","first"), dur=("dur","sum"), pf=("pf","sum"), pa=("pa","sum"),
                                op=("op","sum"), dp=("dp","sum"), exp=("exp","sum"))
    g = B.groupby("player")
    out = pd.DataFrame({"season": s, "min": g.dur.sum()/60, "games": g.game_id.nunique(), "stakes": g.li_dur.sum()/g.dur.sum(),
        "opp_starters": (B.opp*B.dur).groupby(B.player).sum()/g.dur.sum(),
        "on_net": (g.pf.sum() - g.pa.sum())/((g.op.sum() + g.dp.sum())/2)*100})
    gs = B.groupby(["player","game_id","side"]).size().reset_index()[["player","game_id","side"]]
    tt = gs.join(team, on=["game_id","side"]).join(tcl, on=["game_id","side"]).groupby("player").sum(numeric_only=True)
    out["clutch_share"] = g.cd.sum()/tt.cd.where(tt.cd > 600)*100; out["crunch_share"] = g.kd.sum()/tt.kd.where(tt.kd > 1800)*100
    out["pace_diff"] = (g.op.sum() + g.dp.sum())/2/g.dur.sum()*2880 - ((tt.op - g.op.sum()) + (tt.dp - g.dp.sum()))/2/(tt.dur - g.dur.sum()).where(lambda x: x > 3000)*2880
    for nm, sel in (("blowout_share", st.state == 3), ("close_share", st.state <= 1)):
        out[nm] = st[sel].groupby("player").dur.sum().reindex(out.index).fillna(0)/(out["min"]*60)*100
    for nm, sg in (("trail_net", -1), ("lead_net", 1)):
        x = st[(st.state.isin([1, 2])) & (st.psgn == sg)].groupby("player")[["dur","pf","pa","op","dp"]].sum()
        out[nm] = ((x.pf - x.pa)/((x.op + x.dp)/2)*100).where(x.dur >= 100*60)
        if sg == -1: out["trail_off"] = (x.pf/x.op*100).where(x.dur >= 100*60)
    x = st.groupby("player")[["pf","pa","exp","op","dp"]].sum()
    out["beyond_lineup"] = ((x.pf - x.pa) - x.exp)/((x.op + x.dp)/2)*100
    out["rapm_plain"] = R["plain"][s].net.reindex(out.index); out["rapm_season"] = rat.net.reindex(out.index)
    out["rapm_off"] = rat.o.reindex(out.index); out["rapm_def"] = rat.d.reindex(out.index); out["rapm_pooled"] = R["pooled"].net.reindex(out.index)
    rows_all.append(out.reset_index().rename(columns={"index": "player"}))
    print(s, len(out), f"{time.time()-t0:.0f}s", flush=True)
M = pd.concat(rows_all, ignore_index=True)
M.to_csv(os.path.join(OD, "bench_metrics_by_season.csv"), index=False)
# year-over-year stability: players with 500+ bench minutes in consecutive seasons
E = M[M["min"] >= 500]; idx = {s: i for i, s in enumerate(seasons)}; E = E.assign(si=E.season.map(idx))
nxt = E.assign(si=E.si - 1)
J = E.merge(nxt, on=["player","si"], suffixes=("", "_next"))
metrics = ["rapm_plain","rapm_season","rapm_off","rapm_def","on_net","beyond_lineup","trail_net","trail_off","lead_net","stakes","clutch_share","crunch_share","close_share","blowout_share","opp_starters","pace_diff"]
stab = []
for m in metrics:
    a, b = J[m], J[m + "_next"]; ok = a.notna() & b.notna()
    c_next = J.loc[a.notna() & J.on_net_next.notna(), [m, "on_net_next"]].corr().iloc[0, 1]
    stab.append({"metric": m, "year_over_year_r": round(a[ok].corr(b[ok]), 2), "predicts_next_on_court_net_r": round(c_next, 2), "pairs": int(ok.sum())})
ST = pd.DataFrame(stab); print(ST.to_string(index=False), flush=True); ST.to_csv(os.path.join(OD, "metric_stability.csv"), index=False)
print("beyond_lineup league mean (500+):", round(E.beyond_lineup.mean(), 2), "| pairs:", len(J), f"{time.time()-t0:.0f}s")
