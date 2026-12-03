"""Dashboard data for the LBV version: lbv.json (players), situ.json (situation x opponent-defense value), coach.json
(rosters with LBV ratings + usual fives by moment + Will's WP model). Inputs: lbv/out/*.csv, staging/data.json (coach
trust), old staging/coach.json (usual fives), out/seasons.log (pace)."""
import os, json, ast, math, pandas as pd, numpy as np
W = os.environ.get("BENCH_WORK", "/home/claude/work")
L = pd.read_csv(f"{W}/lbv/out/lbv_players.csv")
OLD = json.load(open(f"{W}/staging/data.json")); SEAS = OLD["seasons"]; si_of = {s: i for i, s in enumerate(SEAS)}
KS = {(r[0], r[1]): r[OLD["cols"].index("ks")] for r in OLD["rows"]}
BM = {(r[0], r[1]): r[OLD["cols"].index("m")] for r in OLD["rows"]}
L["si"] = L.season.map(si_of)
L = L[L.minutes >= 300].copy()
r2 = lambda v, n=2: None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), n)
cols = ["p", "si", "t", "be", "gp", "gs", "bp", "mpg", "min", "lbv", "lo", "hi", "l100", "s100", "o", "d", "ks", "bm"]
rows = []
for r in L.itertuples():
    rows.append([r.player, int(r.si), r.team, int(r.bench_eligible), int(r.gp), int(r.gs), r2(r.bench_pct, 3), r2(r.mpg, 1), int(round(r.minutes)),
                 r2(r.lbv, 1), r2(r.lbv_lo, 1), r2(r.lbv_hi, 1), r2(r.lbv100), r2(r.sd_lbv100), r2(r.o), r2(r.d), KS.get((r.player, int(r.si))), BM.get((r.player, int(r.si)))])
R = pd.read_csv(f"{W}/lbv/out/replacement.csv")
LOG = {}
for l in open(f"{W}/out/seasons.log"):
    if l.strip().startswith("{"): d = ast.literal_eval(l.strip()); LOG[d["season"]] = d["pace"]
K = pd.read_csv(f"{W}/lbv/out/situ_k.csv")
rk = {r.situation: round(float(r.r), 2) for r in K.itertuples()}
json.dump({"seasons": SEAS, "cols": cols, "rows": rows, "pace": [LOG[s] for s in SEAS],
           "repl": [[r2(a), r2(b)] for a, b in zip(R.repl_o, R.repl_d)], "lg": [[r2(a), r2(b)] for a, b in zip(R.lg_mean_o, R.lg_mean_d)],
           "r": rk}, open(f"{W}/staging/lbv.json", "w"), separators=(",", ":"), ensure_ascii=False)
print("lbv.json rows", len(rows), os.path.getsize(f"{W}/staging/lbv.json") // 1024, "KB")
# ---- situations: bench-eligible rows only
SITS = ["all", "home", "away", "b2b", "trail10_q13", "lead10_q13", "clutch", "clutch_trail", "clutch_lead_tied", "high_lev"]; TIERS = ["all", "top", "mid", "bottom"]
S = pd.read_csv(f"{W}/lbv/out/situ.csv", usecols=["player", "team", "season", "situation", "tier", "n_off", "n_def", "situational_lbv100", "situational_lbv_total", "w", "flag"])
be = L[L.bench_eligible == 1][["player", "team", "season"]]
S = S.merge(be, on=["player", "team", "season"])
idx = {(r[0], r[1], SEAS[r[2]] if False else None): i for i, r in enumerate(rows)}
key = {(r[0], SEAS[r[1]], r[2]): i for i, r in enumerate(rows)}
fl = {"ok": 0, "limited": 1, "thin": 2}
out = {}
for r in S.itertuples():
    i = key.get((r.player, r.season, r.team))
    if i is None: continue
    j = SITS.index(r.situation) * 4 + TIERS.index(r.tier)
    out.setdefault(i, [None] * 40)[j] = [int(r.n_off + r.n_def), r2(r.situational_lbv_total, 1), r2(r.situational_lbv100, 2), r2(r.w, 3), fl.get(r.flag, 2)]
json.dump({"sits": SITS, "tiers": TIERS, "cols": ["n", "tot", "s100", "w", "flag"], "rows": [[i, v] for i, v in out.items()]},
          open(f"{W}/staging/situ.json", "w"), separators=(",", ":"))
print("situ.json players", len(out), os.path.getsize(f"{W}/staging/situ.json") // 1024, "KB")
# ---- coach: rosters with LBV ratings; keep usual fives from the old coach file
OC = json.load(open(f"{W}/staging/coach.json"))
WP = json.load(open(f"{W}/lbv/out/wp_model.json"))
AL = pd.read_csv(f"{W}/lbv/out/lbv_players.csv"); AL["si"] = AL.season.map(si_of)
teams_out = []
for si, S_ in enumerate(SEAS):
    T = {}
    for tm, old in OC["teams"][si].items():
        g = AL[(AL.si == si) & (AL.team == tm) & (AL.minutes >= 100)].sort_values("minutes", ascending=False)
        pl = [[r.player, r2(r.o), r2(r.d), r2(r.sd_lbv100), r2(r.mpg, 1), int(r.gp), int(r.gs), KS.get((r.player, si)), int(r.bench_eligible)] for r in g.itertuples()]
        names = [p[0] for p in pl]; oldn = [p[0] for p in old["players"]]
        at = {}
        for k, v in old["at"].items():
            parts = []
            for x in v.split(";"):
                if not x: parts.append(""); continue
                ids, n = x.split(".")
                five = [oldn[int(c, 36)] for c in ids]
                parts.append("".join(np.base_repr(names.index(p), 36).lower() for p in five) + "." + n if all(p in names for p in five) and len(names) <= 36 else "")
            at[k] = ";".join(parts)
        T[tm] = {"five": [p for p in old["five"] if p in names], "players": pl, "at": at}
    teams_out.append(T)
json.dump({"seasons": SEAS, "wp": {"coef": WP["coef"], "icpt": WP["intercept"], "off": 0.25}, "pace": [LOG[s] for s in SEAS],
           "repl": [[r2(a), r2(b)] for a, b in zip(R.repl_o, R.repl_d)], "teams": teams_out},
          open(f"{W}/staging/coach_lbv.json", "w"), separators=(",", ":"), ensure_ascii=False)
print("coach_lbv.json", os.path.getsize(f"{W}/staging/coach_lbv.json") // 1024, "KB")
