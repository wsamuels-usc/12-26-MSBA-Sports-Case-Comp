"""All-game (starts + bench) steals, blocks, rebounds per player-season, for position labels in the Coach tab."""
import sqlite3, pandas as pd, os
W = "/home/claude/work"; os.makedirs(f"{W}/po2/cache", exist_ok=True)
con = sqlite3.connect(f"file:{W}/out/nba_pbp_2014_2026.db?mode=ro", uri=True)
for yr in range(2014, 2026):
    S = f"{yr}-{str(yr+1)[2:]}"; out = f"{W}/po2/cache/all_{S}.pkl"
    if os.path.exists(out): continue
    ev = pd.read_sql("select event_type, type, player, steal, block from pbp where season=? and game_id like '002%' and (event_type='rebound' or steal is not null or block is not null)", con, params=(S,))
    t = ev.type.fillna(""); rb = ev.event_type == "rebound"
    d = pd.DataFrame({"stl": ev.groupby("steal").size(), "blk": ev.groupby("block").size(),
                      "oreb": ev[rb & t.str.contains("offensive") & ev.player.notna()].groupby("player").size(),
                      "dreb": ev[rb & t.str.contains("defensive") & ev.player.notna()].groupby("player").size()}).fillna(0)
    d.to_pickle(out); print(S, len(d), flush=True)
