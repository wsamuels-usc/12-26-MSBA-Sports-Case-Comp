"""Regular season: per season build
  cache/pg_<season>.pkl   player-game aggregates (all players) incl. split by opposing starters
  cache/ft_<season>.pkl   foul-trouble replacement stints (bench player replacing a starter who sat with early fouls)
Usage: python3 -I rs_build.py [season ...]"""
import sys, os, re, time, sqlite3, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
os.makedirs(f"{W}/analyst/cache", exist_ok=True)
t0 = time.time()
con = sqlite3.connect(f"{W}/out/nba_pbp_2014_2026.db")
TECH = ("technical", "non-unsportsmanlike technical", "hanging technical", "excess timeout technical", "delay technical", "defensive 3 second")


def foul_events(season):
    f = pd.read_sql("select game_id, period, elapsed, team, player, type, description from pbp "
                    "where season=? and event_type='foul' and game_id like '002%' and period<=2", con, params=(season,))
    f = f[~f.type.fillna("").str.contains("technical")]
    f["pf"] = pd.to_numeric(f.description.str.extract(r"\(P(\d+)", expand=False), errors="coerce")
    f["pf"] = f.pf.fillna(pd.to_numeric(f.description.str.extract(r"\((\d+) PF\)", expand=False), errors="coerce"))  # 2025-26 format
    p = f.elapsed.str.split(":", expand=True).astype(float); f["gs"] = (f.period - 1) * 720 + p[0] * 3600 + p[1] * 60 + p[2]
    trouble = f[((f.period == 1) & (f.pf >= 2)) | ((f.period == 2) & (f.pf >= 3))]
    return trouble.sort_values("gs").drop_duplicates(["game_id", "player"])


def foul_stints(season, seg, starters):
    tr = foul_events(season)
    segg = {g: s for g, s in seg[seg.dur > 0].groupby("game_id")}  # zero-length segments carry lineup glitches
    rows = []
    for r in tr.itertuples():
        S = segg.get(r.game_id)
        if S is None: continue
        side = "h" if (r.game_id, "h") in starters and r.player in starters[(r.game_id, "h")] else (
               "a" if r.player in starters.get((r.game_id, "a"), ()) else None)
        if side is None: continue  # only starters
        cols = H if side == "h" else A
        lu = S[cols].values; on = (lu == r.player).any(1)
        after = np.where((S.g0.values >= r.gs - 1))[0]
        if len(after) == 0: continue
        k0 = after[0]
        if not on[max(k0 - 1, 0)] and not on[k0]: continue  # was not on the floor at the foul
        ex = [k for k in after if not on[k]]
        if not ex: continue
        k = ex[0]
        if S.g0.values[k] - r.gs > 30 or k == 0: continue  # did not sit right away
        if S.period.values[k] != r.period: continue
        prev, cur = set(lu[k - 1]), set(lu[k])
        for rep in cur - prev:
            if rep in starters[(r.game_id, side)]: continue  # replacement is another starter -> skip
            j = k; idx = []
            while j < len(S) and rep in set(lu[j]) and S.period.values[j] == r.period:
                idx.append(S.index[j]); j += 1
            rows.append({"game_id": r.game_id, "side": side, "starter": r.player, "player": rep, "period": r.period, "segs": idx})
    return pd.DataFrame(rows)


for season in (sys.argv[1:] or SEASONS):
    L, d = long_table(season)
    L["opp3"] = L.opp_st >= 3
    agg = dict(dur=("dur", "sum"), poss=("poss", "sum"), marg=("marg", "sum"), resid=("resid", "sum"), exp=("exp_oth", "sum"))
    pg = L.groupby(["player", "game_id", "side", "team", "starter"]).agg(**agg).reset_index()
    sp = L.groupby(["player", "game_id", "opp3"]).agg(poss=("poss", "sum"), resid=("resid", "sum")).unstack("opp3").fillna(0)
    sp.columns = [f"{a}_opp{'3' if b else '2'}" for a, b in sp.columns]
    pg = pg.join(sp, on=["player", "game_id"])
    # stint-start state for bench players: score state at the start of each bench stint
    pg["season"] = season
    pg.to_pickle(f"{W}/analyst/cache/pg_{season}.pkl")
    ft = foul_stints(season, d["seg"], d["starters"])
    if len(ft):
        ex = ft.explode("segs").rename(columns={"segs": "seg"})
        ex["seg"] = ex.seg.astype(int)
        m = ex.merge(L[["seg", "player", "poss", "resid", "marg", "dur"]], on=["seg", "player"])
        fts = m.groupby(["game_id", "player", "starter"]).agg(poss=("poss", "sum"), resid=("resid", "sum"), marg=("marg", "sum"), dur=("dur", "sum")).reset_index()
        fts["season"] = season
        fts.to_pickle(f"{W}/analyst/cache/ft_{season}.pkl")
    print(season, len(pg), "foul-trouble stints:", len(ft), f"{time.time()-t0:.0f}s", flush=True)
    del L
