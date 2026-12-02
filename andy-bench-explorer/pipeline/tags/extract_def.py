"""Bench-game totals of steals, blocks, off/def rebounds and personal fouls per player-season.
Bench game = player not in his team's first five on the floor in Q1 (same rule as the rest of the pipeline).
Regular season only (game_id prefix 002). Output: tags/cache/def_{season}.pkl"""
import os, sqlite3, pickle, sys, pandas as pd, numpy as np
W = os.environ.get("BENCH_WORK", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs(f"{W}/tags/cache", exist_ok=True)
con = sqlite3.connect(f"file:{W}/out/nba_pbp_2014_2026.db?mode=ro", uri=True)
for yr in range(2014, 2026):
    S = f"{yr}-{str(yr+1)[2:]}"
    out = f"{W}/tags/cache/def_{S}.pkl"
    if os.path.exists(out): continue
    st = pickle.load(open(f"{W}/seasons/{yr}.pkl", "rb"))["starters"]
    stk = {(g, p) for (g, s), v in st.items() for p in v}
    ev = pd.read_sql("select game_id, event_type, type, player, steal, block from pbp where season=? and game_id like '002%' "
                     "and (event_type in ('rebound','foul') or steal is not null or block is not null)", con, params=(S,))
    bench = lambda col: np.array([isinstance(p, str) and (g, p) not in stk for g, p in zip(ev.game_id, ev[col])])
    t = ev.type.fillna("")
    rb = ev.event_type == "rebound"
    parts = {
        "stl": ev[bench("steal")].groupby("steal").size(),
        "blk": ev[bench("block")].groupby("block").size(),
    }
    mp = bench("player")
    parts["oreb"] = ev[mp & rb & t.str.contains("offensive")].groupby("player").size()
    parts["dreb"] = ev[mp & rb & t.str.contains("defensive")].groupby("player").size()
    parts["pf"] = ev[mp & (ev.event_type == "foul") & ~t.str.contains("technical|offensive")].groupby("player").size()
    df = pd.DataFrame(parts).fillna(0).astype(int); df.index.name = "player"
    df.to_pickle(out); print(S, len(df), df.sum().to_dict(), flush=True)
