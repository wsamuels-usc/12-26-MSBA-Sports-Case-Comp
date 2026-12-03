"""Playoffs: player-game aggregates with expected margin from the other nine players' SAME-season
regular-season recent-level ratings (playoffs are not in those ratings, so no leakage).
Output cache/po_pg_<season>.pkl, cache/po_games_<season>.pkl"""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
t0 = time.time()
for season in SEASONS:
    L, d = long_table(season, kind="po", ratings=RSD[season])
    agg = dict(dur=("dur", "sum"), poss=("poss", "sum"), marg=("marg", "sum"), resid=("resid", "sum"), exp=("exp_oth", "sum"))
    pg = L.groupby(["player", "game_id", "side", "team", "starter"]).agg(**agg).reset_index(); pg["season"] = season
    pg.to_pickle(f"{W}/analyst/cache/po_pg_{season}.pkl")
    g = d["games"].reset_index(); g["season"] = season; g.to_pickle(f"{W}/analyst/cache/po_games_{season}.pkl")
    print(season, len(pg), f"{time.time()-t0:.0f}s", flush=True)
