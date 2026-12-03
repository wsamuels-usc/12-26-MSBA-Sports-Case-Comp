"""Assemble data.json for the multi-season explorer page."""
import pickle, json, math, numpy as np, pandas as pd
H = ["h1","h2","h3","h4","h5"]; A = ["a1","a2","a3","a4","a5"]
M = pd.read_csv("out/bench_metrics_by_season.csv")
RS = pickle.load(open("out/season_ratings_with_sd.pkl", "rb")); R = pickle.load(open("out/ratings.pkl", "rb")); seasons = R["seasons"]
phi = lambda z: 0.5*(1 + math.erf(z/math.sqrt(2)))
teams = []
for s in seasons:
    d = pickle.load(open(f"seasons/{s[:4]}.pkl", "rb")); seg, st = d["seg"], d["starters"]
    parts = []
    for side, cols, tcol in (("h", H, "ht"), ("a", A, "at")):
        for c in cols:
            x = pd.DataFrame({"player": seg[c].values, "team": seg[tcol].values, "game_id": seg.game_id.values, "side": side, "dur": seg.dur.values})
            parts.append(x)
    pl = pd.concat(parts); pl = pl[[p not in st[(g, sd)] for g, sd, p in zip(pl.game_id, pl.side, pl.player)]]
    t = pl.groupby(["player","team"]).dur.sum().reset_index().sort_values("dur").drop_duplicates("player", keep="last")
    starts = pd.concat([pd.Series(sorted(v)) for (g, sd), v in st.items()]).value_counts()
    t["season"] = s; t["starts"] = t.player.map(starts).fillna(0).astype(int); teams.append(t[["player","season","team","starts"]])
T = pd.concat(teams)
M = M.merge(T, on=["player","season"], how="left")
M = M[M["min"] >= 300]
rows = []
for r in M.itertuples():
    h = RS[r.season].loc[r.player]
    r1 = lambda v, n=1: None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), n)
    rows.append([r.player, seasons.index(r.season), r.team, int(r.games), int(r.starts), round(r.min), r1(h.net, 2), r1(h.sd, 2), r1(h.o, 2), r1(h.d, 2), round(phi(h.net/h.sd)*100),
                 r1(r.rapm_plain, 2), r1(r.stakes, 3), r1(r.crunch_share), r1(r.clutch_share), r1(r.opp_starters, 2), r1(r.trail_net), r1(r.lead_net), r1(r.blowout_share), r1(r.pace_diff)])
cols = ["p","si","t","g","st","m","net","sd","o","d","ch","net1","li","ks","cs","opp","trail","lead","blow","pace"]
pooled = R["pooled"]; tot = M.groupby("player")["min"].sum()
era = [[p, round(float(pooled.loc[p].net), 2), round(float(pooled.loc[p].o), 2), round(float(pooled.loc[p].d), 2), int(tot[p]), int(M[M.player == p].season.nunique())] for p in tot[tot >= 3000].index]
stab = pd.read_csv("out/metric_stability.csv").astype(object).where(lambda x: x.notna(), None).to_dict("records"); win = pd.read_csv("out/history_window_test.csv").to_dict("records"); conf = pd.read_csv("out/confidence_test.csv").to_dict("records")
json.dump({"seasons": seasons, "cols": cols, "rows": rows, "era": era, "stability": stab, "window": win, "confidence": conf}, open("out/explorer_data.json", "w"), separators=(",", ":"), ensure_ascii=False)
print(len(rows), "rows", len(era), "era players")
