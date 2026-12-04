"""Add every player's situation values to situ.json (it held bench-eligible players only), so starters show in
'Bench vs. starters' when a situation or opponent-defense filter is on. Same format and cells as build_lbv_dash.py."""
import json, os, sys, pandas as pd
W = os.environ.get("BENCH_WORK", "."); D = sys.argv[1] if len(sys.argv) > 1 else f"{W}/dashboard"
L = json.load(open(f"{D}/lbv.json")); SJ = json.load(open(f"{D}/situ.json")); SEAS = L["seasons"]
SITS, TIERS = SJ["sits"], SJ["tiers"]; fl = {"ok": 0, "limited": 1, "thin": 2}
r2 = lambda v, n: None if v != v else round(float(v), n)
key = {(r[0], SEAS[r[1]], r[2]): i for i, r in enumerate(L["rows"])}
have = {i for i, _ in SJ["rows"]}
C = L["cols"]; R = [dict(zip(C, x)) for x in L["rows"]]
# only rows the Bench vs. starters chart can draw: 10+ min a game, and a starter or a bench player under the loosest filters
show = {i for i, r in enumerate(R) if r["mpg"] >= 10 and (r["gs"] >= r["gp"] * .5 or (r["bp"] >= .5 and r["gp"] >= 20))}
S = pd.read_csv(f"{W}/lbv/out/situ.csv", usecols=["player", "team", "season", "situation", "tier", "n_off", "n_def", "situational_lbv100", "situational_lbv_total", "w", "flag"])
add = {}
for r in S.itertuples():
    i = key.get((r.player, r.season, r.team))
    if i is None or i in have or i not in show: continue
    add.setdefault(i, [None] * 40)[SITS.index(r.situation) * 4 + TIERS.index(r.tier)] = [int(r.n_off + r.n_def), r2(r.situational_lbv_total, 1), r2(r.situational_lbv100, 2), r2(r.w, 3), fl.get(r.flag, 2)]
SJ["rows"] += [[i, v] for i, v in add.items()]
json.dump(SJ, open(f"{D}/situ.json", "w"), separators=(",", ":"))
print("added", len(add), "players; total", len(SJ["rows"]), os.path.getsize(f"{D}/situ.json") // 1024, "KB")
