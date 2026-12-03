"""Segment-level extraction for coach/exec/game ideas (regular season, all 12 seasons) -> lab/cache/*.pkl
Bench = not in that game's first five. Score state for stints = state at stint START."""
import os
import sys, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labcommon import *
from common import long_table
t0 = time.time()
ST, CLK, FAT, TEAM, TCLK, CMB, GAME = [], [], [], [], [], [], []
for s in SEASONS:
    L, d = long_table(s)
    seg = d["seg"]
    # ---------- team-level, segment based
    rat = prior_ratings(s); O = rat.o.to_dict(); D = rat.d.to_dict()
    f = lambda c, M: seg[c].map(M).fillna(UNRATED / 2).values
    Oh = sum(f(c, O) for c in H); Dh = sum(f(c, D) for c in H); Oa = sum(f(c, O) for c in A); Da = sum(f(c, D) for c in A)
    exp_h = seg.ph * (Oh - Da) / 100 - seg.pa * (Oa - Dh) / 100
    nb = {}
    for side, cols in (("h", H), ("a", A)):
        nb[side] = 5 - sum(np.array([p in d["starters"].get((g, side), ()) for g, p in zip(seg.game_id, seg[c])]) for c in cols)
    poss = (seg.ph + seg.pa) / 2
    TS = []
    for side, sg in (("h", 1), ("a", -1)):
        team = seg.ht if sg == 1 else seg["at"]
        T = pd.DataFrame({"team": team.values, "game_id": seg.game_id.values, "nb": nb[side], "dur": seg.dur.values, "poss": poss.values,
                          "marg": sg * (seg.dh - seg.da).values, "resid": sg * ((seg.dh - seg.da) - exp_h).values,
                          "crunch": ((seg.period >= 4) & (seg.m0.abs() <= 10)).values, "g0": seg.g0.values, "period": seg.period.values,
                          "pts": (seg.dh if sg == 1 else seg.da).values})
        T["season"] = s; T["su"] = T.nb >= 3
        TS.append(T)
        cols = H if sg == 1 else A
        st_ = {c: np.array([p in d["starters"].get((g, side), ()) for g, p in zip(seg.game_id, seg[c])]) for c in cols}
        odd = (seg.game_id.str[-1].astype(int) % 2).values
        for c1, c2, c3 in itertools.combinations(cols, 3):
            m = (~st_[c1]) & (~st_[c2]) & (~st_[c3]) & (poss.values > 0)
            if not m.any(): continue
            trio = np.sort(np.column_stack([seg[c1].values[m], seg[c2].values[m], seg[c3].values[m]]), axis=1)
            CMB.append(pd.DataFrame({"season": s, "team": team.values[m], "p1": trio[:, 0], "p2": trio[:, 1], "p3": trio[:, 2], "poss": poss.values[m],
                                     "marg": sg * (seg.dh - seg.da).values[m], "resid": sg * ((seg.dh - seg.da) - exp_h).values[m], "odd": odd[m]}))
    # team-level aggregates over BOTH home and away games (fix: previously grouped per side -> two half-season rows per team)
    if True:
        T = pd.concat(TS, ignore_index=True)
        TEAM.append(T.groupby(["season", "team"]).apply(lambda x: pd.Series({
            "games": x.game_id.nunique(), "bench_min_share": (x.nb * x.dur).sum() / (5 * x.dur.sum()),
            "crunch_bench_share": (x.nb * x.dur * x.crunch).sum() / (5 * (x.dur * x.crunch).sum()),
            "su_min_pg": (x.dur * x.su).sum() / 60 / x.game_id.nunique(), "su_poss": (x.poss * x.su).sum(),
            "su_marg": (x.marg * x.su).sum(), "su_resid": (x.resid * x.su).sum(),
            "su_marg_odd": (x.marg * x.su * (x.game_id.str[-1].astype(int) % 2)).sum(), "su_poss_odd": (x.poss * x.su * (x.game_id.str[-1].astype(int) % 2)).sum()}),
            include_groups=False).reset_index())
        reg = T[T.period <= 4].copy(); reg["mb"] = (reg.g0 // 60).clip(0, 47).astype(int)
        TCLK.append(reg.groupby(["season", "team", "mb"]).apply(lambda x: (x.nb * x.dur).sum() / x.dur.sum(), include_groups=False).rename("nb").reset_index())
    # ---------- game story: per game, bench-unit runs (team has 3+ bench players) starting in a close game (|margin|<=5)
    sgm = seg[seg.dur > 0].copy()
    for side, sg in (("h", 1), ("a", -1)):
        x = pd.DataFrame({"game_id": sgm.game_id, "period": sgm.period, "g0": sgm.g0, "m0": sg * sgm.m0, "su": nb[side][sgm.index] >= 3,
                          "marg": sg * (sgm.dh - sgm.da), "dur": sgm.dur, "team": sgm.ht if sg == 1 else sgm["at"], "opp": sgm["at"] if sg == 1 else sgm.ht})
        x["run"] = ((x.su != x.su.shift()) | (x.game_id != x.game_id.shift()) | (x.period != x.period.shift())).cumsum()
        r = x[x.su].groupby("run").agg(game_id=("game_id", "first"), team=("team", "first"), opp=("opp", "first"), period=("period", "first"),
                                       g0=("g0", "first"), m0=("m0", "first"), marg=("marg", "sum"), dur=("dur", "sum"))
        r["season"] = s; GAME.append(r[r.dur >= 60])
    # ---------- bench stints (player level)
    B = L[~L.starter].sort_values(["player", "seg"]).reset_index(drop=True)
    B = B[B.dur > 0]
    new = (B.player != B.player.shift()) | (B.seg != B.seg.shift() + 1) | (B.period != B.period.shift()) | (B.game_id != B.game_id.shift())
    # zero-length glitch segments were dropped, so allow a gap only through them: recompute adjacency on original seg ids of positive segs
    pos_ids = seg.index[seg.dur > 0]; rank = pd.Series(np.arange(len(pos_ids)), index=pos_ids)
    B["rk"] = B.seg.map(rank).values
    new = (B.player != B.player.shift()) | (B.rk != B.rk.shift() + 1) | (B.period != B.period.shift())
    B["stint"] = new.cumsum()
    B["t_in"] = B.groupby("stint").dur.cumsum() - B.dur  # seconds into stint at segment start
    stt = B.groupby("stint").agg(player=("player", "first"), team=("team", "first"), game_id=("game_id", "first"), period=("period", "first"),
                                 g0=("g0", "first"), lead0=("lead0", "first"), state0=("state", "first"), dur=("dur", "sum"), poss=("poss", "sum"),
                                 marg=("marg", "sum"), resid=("resid", "sum"))
    stt["season"] = s; ST.append(stt)
    B["fb"] = pd.cut(B.t_in, [-1, 180, 360, 540, 1e9], labels=["0-3", "3-6", "6-9", "9+"])
    FAT.append(B.groupby(["player", "fb"], observed=True).agg(poss=("poss", "sum"), marg=("marg", "sum"), resid=("resid", "sum")).reset_index().assign(season=s))
    # ---------- rotation clock (regulation only): seconds on court per 3-minute window over his bench games
    R = B[B.period <= 4].copy(); R["w"] = (R.g0 // 180).clip(0, 15).astype(int)
    c = R.groupby(["player", "w"]).dur.sum().unstack(fill_value=0)
    ng = B.groupby("player").game_id.nunique()
    CLK.append((c.div(ng * 180, axis=0) * 100).round(0).assign(season=s, games=ng, team=B.groupby("player").team.agg(lambda z: z.value_counts().index[0])))
    print(s, f"{time.time()-t0:.0f}s", flush=True)
    del L, B
pd.concat(ST).to_pickle(f"{CACHE}/stints.pkl"); pd.concat(FAT).to_pickle(f"{CACHE}/fatigue.pkl"); pd.concat(CLK).to_pickle(f"{CACHE}/clock.pkl")
pd.concat(TEAM).to_pickle(f"{CACHE}/team.pkl"); pd.concat(TCLK).to_pickle(f"{CACHE}/team_clock.pkl"); pd.concat(GAME).to_pickle(f"{CACHE}/bench_runs.pkl")
C = pd.concat(CMB); C = C.groupby(["season", "team", "p1", "p2", "p3", "odd"]).agg(poss=("poss", "sum"), marg=("marg", "sum"), resid=("resid", "sum")).reset_index()
C.to_pickle(f"{CACHE}/combos.pkl")
print("done", f"{time.time()-t0:.0f}s")
