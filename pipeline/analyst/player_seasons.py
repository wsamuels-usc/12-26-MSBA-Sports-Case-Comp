"""Regular-season player-season summary used by all idea scripts -> cache/ps.pkl"""
import os
import sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
M = pd.read_csv(f"{W}/out/bench_metrics_by_season.csv")
rows = []
for s in SEASONS:
    pg = pd.read_pickle(f"{W}/analyst/cache/pg_{s}.pkl")
    pg = pg.sort_values("game_id")
    g = pg.groupby("player")
    b = pg[~pg.starter].groupby("player")
    st = pg[pg.starter].groupby("player")
    out = pd.DataFrame({
        "season": s, "games": g.game_id.nunique(), "starts": pg[pg.starter].groupby("player").game_id.nunique(),
        "min_all": g.dur.sum() / 60, "poss_all": g.poss.sum(), "resid_all": g.resid.sum() / g.poss.sum() * 100,
        "min_bench": b.dur.sum() / 60, "poss_bench": b.poss.sum(), "resid_bench": b.resid.sum() / b.poss.sum() * 100,
        "rawnet_bench": b.marg.sum() / b.poss.sum() * 100,
        "min_start": st.dur.sum() / 60, "resid_start": st.resid.sum() / st.poss.sum() * 100, "rawnet_start": st.marg.sum() / st.poss.sum() * 100,
        "team_main": pg.groupby(["player", "team"]).poss.sum().reset_index().sort_values("poss").drop_duplicates("player", keep="last").set_index("player").team,
        "team_last": g.team.last(),
    })
    out["starts"] = out.starts.fillna(0); out["start_share"] = out.starts / out.games
    r = RSD[s]; out["rating"] = r.net.reindex(out.index); out["rating_sd"] = r.sd.reindex(out.index)
    pr = prior_ratings(s) if s != SEASONS[0] else None
    out["rating_prior"] = pr.net.reindex(out.index) if pr is not None else np.nan
    rows.append(out.reset_index().rename(columns={"index": "player"}))
P = pd.concat(rows, ignore_index=True)
P = P.merge(M[["player", "season", "crunch_share", "opp_starters", "on_net"]], on=["player", "season"], how="left")
P.to_pickle(f"{W}/analyst/cache/ps.pkl"); print(P.shape); print(P.describe().T.round(2).to_string())
