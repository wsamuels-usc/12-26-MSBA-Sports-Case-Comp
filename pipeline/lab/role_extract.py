"""Event-level role stats per player-game (regular season) -> lab/cache/role_pg_<season>.pkl
fga/fgm, 3pa/3pm (description contains '3PT'), rim (<=4 ft, non-3), mid (other 2s), assisted makes, FT, turnovers, fouls drawn
(fouls drawn = foul rows whose `opponent` is the player, technicals excluded)."""
import os
import sqlite3, sys, time, numpy as np, pandas as pd
W = os.environ.get("BENCH_WORK", "."); t0 = time.time()
con = sqlite3.connect(f"{W}/out/nba_pbp_2014_2026.db")
SEASONS = [f"{y}-{str(y+1)[2:]}" for y in range(2014, 2026)]
for s in (sys.argv[1:] or SEASONS):
    q = ("select game_id, event_type, type, player, assist, opponent, result, points, shot_distance, description from pbp "
         "where season=? and game_id like '002%' and event_type in ('shot','free throw','turnover','foul')")
    e = pd.read_sql(q, con, params=(s,))
    for c in ["player", "assist", "opponent"]:
        e[c] = e[c].where(e[c].isna(), e[c].astype(str).str.split("/", n=1).str[-1])
    sh = e[e.event_type == "shot"].copy()
    sh["made"] = sh.result == "made"
    sh["three"] = sh.description.str.contains("3PT", na=False) | sh.type.str.contains("3pt", na=False)
    sh["rim"] = (~sh.three) & (pd.to_numeric(sh.shot_distance, errors="coerce") <= 4)
    sh["mid"] = (~sh.three) & ~sh.rim
    sh["ast"] = sh.made & sh.assist.notna()
    sh["pts"] = np.where(sh.made, np.where(sh.three, 3, 2), 0)
    g = sh.groupby(["player", "game_id"])
    out = pd.DataFrame({"fga": g.size(), "fgm": g.made.sum(), "a3": g.three.sum(), "m3": g.apply(lambda x: (x.made & x.three).sum(), include_groups=False),
                        "arim": g.rim.sum(), "mrim": g.apply(lambda x: (x.made & x.rim).sum(), include_groups=False),
                        "amid": g.mid.sum(), "mmid": g.apply(lambda x: (x.made & x.mid).sum(), include_groups=False),
                        "astm": g.ast.sum(), "spts": g.pts.sum()})
    ft = e[e.event_type == "free throw"]
    ft = ft[~ft.type.fillna("").str.contains("technical|flagrant", regex=True) | True]
    fg = ft.groupby(["player", "game_id"]); out = out.join(pd.DataFrame({"fta": fg.size(), "ftm": fg.apply(lambda x: (x.result == "made").sum(), include_groups=False)}), how="outer")
    to = e[(e.event_type == "turnover") & e.player.notna()].groupby(["player", "game_id"]).size().rename("tov"); out = out.join(to, how="outer")
    fo = e[(e.event_type == "foul") & e.opponent.notna() & ~e.type.fillna("").str.contains("technical") & ~e.type.fillna("").str.contains("offensive")]
    out = out.join(fo.groupby(["opponent", "game_id"]).size().rename("fd").rename_axis(["player", "game_id"]), how="outer")
    ast = sh[sh.ast].groupby(["assist", "game_id"]).size().rename("ast").rename_axis(["player", "game_id"]); out = out.join(ast, how="outer")
    out = out.fillna(0).reset_index(); out["season"] = s
    out.to_pickle(f"{W}/lab/cache/role_pg_{s}.pkl")
    print(s, len(out), f"{time.time()-t0:.0f}s", flush=True)
