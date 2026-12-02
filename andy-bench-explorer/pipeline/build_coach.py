"""Data for Coach mode: per season and team, the roster with each player's offense/defense ratings (recent level),
uncertainty, minutes, starts and coach trust, the usual starting five, plus the season's win-probability model and pace.
Inputs: seasons/{yr}.pkl, out/season_ratings_with_sd.pkl, out/seasons.log, staging/data.json. Output: staging/coach.json"""
import os, json, ast, pickle, collections, pandas as pd, numpy as np
W = os.environ.get("BENCH_WORK", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = json.load(open(f"{W}/staging/data.json")); SEAS = D["seasons"]
KS = {(r[0], r[1]): r[8] for r in D["rows"]}
RS = pickle.load(open(f"{W}/out/season_ratings_with_sd.pkl", "rb"))
LOG = {}
for l in open(f"{W}/out/seasons.log"):
    l = l.strip()
    if l.startswith("{"): d = ast.literal_eval(l); LOG[d["season"]] = d
out = {"seasons": SEAS, "wp": [], "pace": [], "teams": []}
for si, S in enumerate(SEAS):
    yr = int(S[:4]); P = pickle.load(open(f"{W}/seasons/{yr}.pkl", "rb"))
    seg, st = P["seg"], P["starters"]
    seg = seg[seg.game_id.str.startswith("002")]
    rows = []
    for side, tcol in [("h", "ht"), ("a", "at")]:
        for i in range(1, 6):
            rows.append(pd.DataFrame({"team": seg[tcol].values, "player": seg[f"{side}{i}"].values, "dur": seg.dur.values, "game": seg.game_id.values}))
    L = pd.concat(rows)
    mins = L.groupby(["team", "player"]).agg(sec=("dur", "sum"), gp=("game", "nunique")).reset_index()
    games = pd.Series(P["games"].index)
    gs = collections.Counter()
    for (g, s), five in st.items():
        if not str(g).startswith("002"): continue
        tm = P["games"].loc[g, "ht" if s == "h" else "at"]
        for p in five: gs[(tm, p)] += 1
    rs = RS[S]
    teams = {}
    for tm, grp in mins.groupby("team"):
        grp = grp[grp.sec >= 100 * 60].copy()
        grp["gs"] = [gs[(tm, p)] for p in grp.player]
        grp = grp.sort_values("sec", ascending=False)
        five = grp.sort_values(["gs", "sec"], ascending=False).player.head(5).tolist()
        pl = []
        for _, r in grp.iterrows():
            if r.player not in rs.index: continue
            x = rs.loc[r.player]
            pl.append([r.player, round(float(x.o), 2), round(float(x.d), 2), round(float(x.sd), 2),
                       round(r.sec / 60 / r.gp, 1), int(r.gp), int(r.gs), KS.get((r.player, si))])
        teams[tm] = {"five": five, "players": pl, "at": {}}
    # usual five on the floor at each moment: quarter x time left x score bucket (behind by 9+, within 8, ahead by 9+)
    GRID_T = [720, 540, 360, 180, 60]
    g0, end = seg.g0.values, (seg.g0 + seg.dur).values
    for q in range(1, 6):
        for t in GRID_T:
            if q == 5 and t > 300: continue
            E = (q - 1) * 720 + (720 - t) if q <= 4 else 2880 + (300 - t)
            hit = seg[(g0 <= E) & (end > E) & ((seg.period == q) if q <= 4 else (seg.period == 5))]
            cnt = collections.defaultdict(collections.Counter)
            for side, tcol, sg in [("h", "ht", 1), ("a", "at", -1)]:
                fives = hit[[f"{side}{i}" for i in range(1, 6)]].values
                mm = hit.m0.values * sg
                for tm, f5, m in zip(hit[tcol].values, fives, mm):
                    b = 0 if m <= -9 else 2 if m >= 9 else 1
                    cnt[(tm, b)][tuple(sorted(f5))] += 1
            for (tm, b), c in cnt.items():
                if tm not in teams: continue
                names = [p[0] for p in teams[tm]["players"]]
                for f5, n in c.most_common():
                    if all(p in names for p in f5):
                        k = f"{q}|{t}"; cur = teams[tm]["at"].get(k, ["", "", ""])
                        cur[b] = "".join(np.base_repr(names.index(p), 36).lower() for p in f5) + "." + str(n)
                        teams[tm]["at"][k] = cur; break
    for tm in teams: teams[tm]["at"] = {k: ";".join(v) for k, v in teams[tm]["at"].items()}
    out["teams"].append(teams)
    out["wp"].append(LOG[S]["wp_coef"]); out["pace"].append(LOG[S]["pace"])
    print(S, len(teams), sum(len(t["players"]) for t in teams.values()), flush=True)
json.dump(out, open(f"{W}/staging/coach.json", "w"), separators=(",", ":"))
print("KB", os.path.getsize(f"{W}/staging/coach.json") // 1024)
t = out["teams"][SEAS.index("2023-24")]["MIN"]; nm = [p[0] for p in t["players"]]
for k in ["2|720", "2|360", "4|180", "4|540", "5|300"]: print(k, t["at"].get(k))
