"""Add garbage-time-free impact (net_g, sd_g, ch_g) to staging/data.json. Run after gt_ratings.py."""
import os, json, math, pickle
W = os.environ.get("BENCH_WORK", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = json.load(open(f"{W}/staging/data.json")); B = pickle.load(open(f"{W}/out/season_ratings_nogt.pkl", "rb"))
phi = lambda z: 0.5*(1 + math.erf(z/math.sqrt(2)))
cols = [c for c in D["cols"] if c not in ("net_g", "sd_g", "ch_g")]; ip, isi = cols.index("p"), cols.index("si")
rows = []
for r in D["rows"]:
    r = r[:len(cols)]; x = B[D["seasons"][r[isi]]].loc[r[ip]]
    rows.append(r + [round(float(x.net), 2), round(float(x.sd), 2), round(phi(x.net/x.sd)*100)])
D["cols"] = cols + ["net_g", "sd_g", "ch_g"]; D["rows"] = rows
import ast
LOG = {}
for l in open(f"{W}/out/seasons.log"):
    if l.strip().startswith("{"): d = ast.literal_eval(l.strip()); LOG[d["season"]] = d["pace"]
D["pace"] = [LOG[s] for s in D["seasons"]]
json.dump(D, open(f"{W}/staging/data.json", "w"), separators=(",", ":"), ensure_ascii=False)
print("ok", len(rows), D["cols"])
