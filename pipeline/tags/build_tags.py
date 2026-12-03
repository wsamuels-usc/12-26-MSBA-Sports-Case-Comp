"""Role tags for bench players: what each player brings (skills) and what to watch out for.
Rule-based, transparent: each tag fires when a player ranks high/low among the same season's bench players
with 500+ bench minutes (percentile within season, so eras are comparable). Every tag carries its evidence.
Inputs: staging/data.json, staging/compare.json, lab/cache/role_pg_*.pkl, tags/cache/def_*.pkl, out/season_ratings_with_sd.pkl
Output: staging/tags.json, tags/tag_persistence.csv"""
import os, json, pickle, pandas as pd, numpy as np
W = os.environ.get("BENCH_WORK", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = json.load(open(f"{W}/staging/data.json")); C = json.load(open(f"{W}/staging/compare.json"))
SEAS = D["seasons"]
base = pd.DataFrame(D["rows"], columns=D["cols"]).merge(pd.DataFrame(C["rows"], columns=C["cols"]), on=["p", "si"], how="left")
base = base[base.m >= 300].copy()
base["small"] = base.m < 500   # 300-499 bench minutes: tagged against the 500+ pool, flagged "small sample"
STYLE = ["pts36", "ts", "three", "rim", "sc", "ast", "tov", "fd"]
# LBV ratings (Will's spec: chained 3-season RAPM); one row per player-season (o/d are player-level), main team
LB = pd.read_csv(f"{W}/lbv/out/lbv_players.csv").sort_values("minutes").drop_duplicates(["player", "season"], keep="last").set_index(["season", "player"])
parts = []
for si, S in enumerate(SEAS):
    yr = int(S[:4]); st = pickle.load(open(f"{W}/seasons/{yr}.pkl", "rb"))["starters"]
    stk = {(g, p) for (g, s), v in st.items() for p in v}
    r = pd.read_pickle(f"{W}/lab/cache/role_pg_{S}.pkl")
    r = r[[(g, p) not in stk for g, p in zip(r.game_id, r.player)]].groupby("player").sum(numeric_only=True)
    d = pd.read_pickle(f"{W}/tags/cache/def_{S}.pkl")
    x = base[base.si == si].set_index("p").join(r[["fga", "fta", "tov", "a3", "m3"]].rename(columns={"tov": "tovn"}), how="left").join(d, how="left")
    # style stats for players under 500 bench minutes (same formulas as the Compare view: lab ideas_role.py)
    rr = r.reindex(x.index); kk = 36 / x.m; pts = rr.spts + rr.ftm; miss = x.pts36.isna()
    fill = pd.DataFrame({"pts36": pts * kk, "ts": pts / (2 * (rr.fga + .44 * rr.fta)) * 100, "three": rr.a3 / rr.fga * 100, "rim": rr.arim / rr.fga * 100,
                         "sc": (rr.fgm - rr.astm) / rr.fgm * 100, "ast": rr.ast * kk, "tov": rr.tov * kk, "fd": rr.fd * kk})
    for c in STYLE: x.loc[miss, c] = fill.loc[miss, c]
    lb = LB.xs(S, level="season") if S in LB.index.get_level_values(0) else LB.iloc[:0]
    x["o"] = lb.o.reindex(x.index); x["d"] = lb.d.reindex(x.index); x["lbv"] = lb.lbv.reindex(x.index); x["lbv_lo"] = lb.lbv_lo.reindex(x.index); x["lbv100"] = lb.lbv100.reindex(x.index)
    k = 36 / x.m
    for c in ["stl", "blk", "oreb", "dreb", "pf"]: x[c + "36"] = x[c].fillna(0) * k
    x["reb36"] = x.oreb36 + x.dreb36
    x["stocks36"] = x.stl36 + x.blk36
    x["use36"] = (x.fga + .44 * x.fta + x.tovn) * k
    x["tovr"] = x.tovn / (x.fga + .44 * x.fta + x.tovn)
    x["p3"] = np.where(x.a3 >= 100, x.m3 / x.a3 * 100, np.nan)
    x["si"] = si
    parts.append(x)
X = pd.concat(parts)
X["p_"] = X.index
prev = X[["p_", "si", "a3", "m3"]].assign(si=lambda d: d.si + 1).rename(columns={"a3": "a3p", "m3": "m3p"})
X = X.merge(prev, on=["p_", "si"], how="left").set_index("p_"); X.index.name = None
X["a3t"] = X.a3 + X.a3p.fillna(0); X["m3t"] = X.m3 + X.m3p.fillna(0)
# shrink small samples toward the season's bench average (empirical Bayes; prior strength fitted from the data:
# about 700 three-point attempts, in line with published stabilization research). Cuts next-season prediction error ~20%.
def eb_k(m, n):
    mu = m.sum() / n.sum(); p = m / n
    vb = np.average((p - mu) ** 2, weights=n) - np.mean(mu * (1 - mu) / n)
    return mu, mu * (1 - mu) / max(vb, 1e-6) - 1
SHRINK = {}
for si_, g in X.groupby("si"):
    f = g[g.a3 >= 100]; mu3, k3 = eb_k(f.m3, f.a3)
    pl = g.fga + .44 * g.fta + g.tovn; f2 = g[pl >= 30]; mut, kt = eb_k(f2.tovn, (f2.fga + .44 * f2.fta + f2.tovn))
    SHRINK[si_] = (mu3, k3, mut, kt)
# one prior strength for all seasons (median of the per-season fits; single seasons are too noisy on their own)
K3 = float(np.median([t[1] for t in SHRINK.values()])); KT = float(np.median([t[3] for t in SHRINK.values()]))
SHRINK = {i: (t[0], K3, t[2], KT) for i, t in SHRINK.items()}
print(f"prior strength: 3P% = {K3:.0f} attempts, turnover rate = {KT:.0f} plays")
X["k3"] = X.si.map(lambda i: SHRINK[i][1]); X["mu3"] = X.si.map(lambda i: SHRINK[i][0])
X["p3raw"] = np.where(X.a3t >= 100, X.m3t / X.a3t * 100, np.nan)
X["p3"] = np.where(X.a3t >= 100, (X.m3t + X.mu3 * X.k3) / (X.a3t + X.k3) * 100, np.nan)
plays = X.fga + .44 * X.fta + X.tovn
X["tovr_raw"] = X.tovr
X["tovr"] = (X.tovn + X.si.map(lambda i: SHRINK[i][2] * SHRINK[i][3])) / (plays + X.si.map(lambda i: SHRINK[i][3]))

cols = ["pts36", "ts", "three", "rim", "sc", "ast", "tov", "fd", "stl36", "blk36", "oreb36", "dreb36", "reb36", "stocks36", "pf36", "use36", "tovr", "p3", "o", "d", "ch", "ks", "net"]
# percentiles: 500+ players ranked among themselves (as before); 300-499 players placed within that same 500+ pool
P = pd.DataFrame(index=X.index, columns=cols, dtype=float)
big = ~X.small.astype(bool)
P.loc[big] = (X[big].groupby("si")[cols].rank(pct=True) * 100).values
for si_ in X.si.unique():
    sm = (X.si == si_) & ~big
    if not sm.any(): continue
    for c in cols:
        pool = np.sort(X.loc[(X.si == si_) & big, c].dropna().values)
        if not len(pool): continue
        v = X.loc[sm, c].values; lt = np.searchsorted(pool, v, "left"); le = np.searchsorted(pool, v, "right")
        P.loc[sm, c] = np.where(np.isnan(v), np.nan, (lt + (le - lt + 1) / 2) / len(pool) * 100)
X = X.reset_index().rename(columns={"index": "p"}); P = P.reset_index(drop=True)
top = lambda v: f"top {max(1, round(100 - v))}%"
bot = lambda v: f"bottom {max(1, round(v))}%"
f1 = lambda v: f"{v:.1f}"
# tag: (id, label, kind, test(x,p), evidence(x,p), strength(x,p))
TAGS = [
 ("io", "Instant offense", "skill", lambda x, p: p.pts36 >= 75 and p.sc >= 55,
  lambda x, p: f"{f1(x.pts36)} pts per 36 ({top(p.pts36)}); {x.sc:.0f}% of his makes unassisted", lambda x, p: p.pts36),
 ("su", "Spot-up shooter", "skill", lambda x, p: p.three >= 70 and p.sc <= 50 and not (p.p3 < 35),
  lambda x, p: f"{x.three:.0f}% of shots are threes ({top(p.three)}); mostly assisted" + (f", hits {x.p3raw:.1f}%" if x.p3raw == x.p3raw else ""), lambda x, p: p.three),
 ("ks", "Knock-down shooter", "skill", lambda x, p: p.p3 >= 80,
  lambda x, p: f"{x.p3raw:.1f}% from three on {int(x.a3t)} bench attempts over two seasons; {x.p3:.1f}% after adjusting for sample size ({top(p.p3)})", lambda x, p: p.p3),
 ("rf", "Rim finisher", "skill", lambda x, p: p.rim >= 75 and (p.sc <= 50 or p.oreb36 >= 70),
  lambda x, p: f"{x.rim:.0f}% of shots at the rim ({top(p.rim)}), " + ("lobs, cuts and putbacks" if p.oreb36 >= 70 else "mostly set up by teammates"), lambda x, p: p.rim),
 ("dr", "Downhill driver", "skill", lambda x, p: p.rim >= 60 and p.fd >= 70 and p.sc >= 50 and p.reb36 < 70,
  lambda x, p: f"draws {f1(x.fd)} fouls per 36 ({top(p.fd)}) attacking the rim, creates his own looks", lambda x, p: p.fd),
 ("pm", "Secondary playmaker", "skill", lambda x, p: p.ast >= 75 and p.tovr <= 65,
  lambda x, p: f"{f1(x.ast)} assists per 36 ({top(p.ast)}) without many turnovers", lambda x, p: p.ast),
 ("rb", "Rebounder", "skill", lambda x, p: p.reb36 >= 80,
  lambda x, p: f"{f1(x.reb36)} rebounds per 36 ({top(p.reb36)}), {f1(x.oreb36)} offensive", lambda x, p: p.reb36),
 ("rp", "Rim protector", "skill", lambda x, p: p.blk36 >= 80,
  lambda x, p: f"{f1(x.blk36)} blocks per 36 ({top(p.blk36)})", lambda x, p: p.blk36),
 ("ds", "Disruptor (steals)", "skill", lambda x, p: p.stl36 >= 80,
  lambda x, p: f"{f1(x.stl36)} steals per 36 ({top(p.stl36)})", lambda x, p: p.stl36),
 ("df", "Defense-first", "skill", lambda x, p: p.d >= 75 and p.stocks36 >= 55,
  lambda x, p: f"team allows {f1(x.d)} fewer pts per 100 with him ({top(p.d)}), backed by {f1(x.stocks36)} steals+blocks per 36", lambda x, p: p.d),
 ("3d", "3-and-D", "skill", lambda x, p: p.three >= 60 and not (p.p3 < 45) and x.a3 >= 100 and p.d >= 55 and p.stocks36 >= 50,
  lambda x, p: f"{x.three:.0f}% of shots are threes at {x.p3raw:.1f}%, and team defends better with him ({x.d:+.1f})", lambda x, p: (p.three + p.d) / 2),
 ("gl", "Low-mistake glue guy", "skill", lambda x, p: x.lbv_lo > 0 and p.use36 <= 45 and p.tovr <= 45,
  lambda x, p: f"clearly above replacement (LBV {x.lbv:+.0f}, likely range stays above 0) while using few possessions and rarely turning it over", lambda x, p: x.lbv100 * 10),
 ("tl", "Trusted late", "skill", lambda x, p: p.ks >= 80,
  lambda x, p: f"plays {x.ks:.0f}% of crunch-time minutes in his bench games ({top(p.ks)})", lambda x, p: p.ks),
 # watch-outs
 ("to", "Turnover-prone", "weak", lambda x, p: p.tovr >= 80,
  lambda x, p: f"turns it over on {x.tovr_raw*100:.0f}% of the plays he finishes ({bot(100 - p.tovr).replace('bottom', 'worst')})", lambda x, p: p.tovr),
 ("iv", "Inefficient volume", "weak", lambda x, p: p.pts36 >= 55 and p.ts <= 25,
  lambda x, p: f"shoots a lot ({f1(x.pts36)} pts per 36) at {x.ts:.1f}% true shooting ({bot(p.ts)})", lambda x, p: 100 - p.ts),
 ("fp", "Foul-prone", "weak", lambda x, p: p.pf36 >= 85,
  lambda x, p: f"{f1(x.pf36)} fouls per 36 ({top(p.pf36)} for fouls)", lambda x, p: p.pf36),
 ("ns", "Doesn't space the floor", "weak", lambda x, p: p.three <= 15,
  lambda x, p: f"only {x.three:.0f}% of shots are threes ({bot(p.three)}); defenses can sag off", lambda x, p: 100 - p.three),
 ("ms", "Misses from three", "weak", lambda x, p: p.p3 <= 15,
  lambda x, p: f"{x.p3raw:.1f}% from three on {int(x.a3t)} bench attempts over two seasons; {x.p3:.1f}% after adjusting for sample size ({bot(p.p3)})", lambda x, p: 100 - p.p3),
 ("ls", "Limited scorer", "weak", lambda x, p: p.pts36 <= 20,
  lambda x, p: f"{f1(x.pts36)} pts per 36 ({bot(p.pts36)})", lambda x, p: 100 - p.pts36),
 ("dc", "Defense a concern", "weak", lambda x, p: p.d <= 20 and p.stocks36 <= 45,
  lambda x, p: f"team allows {f1(-x.d)} more pts per 100 with him ({bot(p.d)}), few steals or blocks", lambda x, p: 100 - p.d),
]
def safe(fn, x, p):
    try: return bool(fn(x, p))
    except Exception: return False
rows, hits = [], []
for i in range(len(X)):
    x, p = X.iloc[i], P.iloc[i]
    if pd.isna(x.pts36): continue
    got = []
    for tid, lab, kind, test, ev, stren in TAGS:
        if safe(test, x, p):
            got.append((kind, stren(x, p), tid, ev(x, p)))
            hits.append((x.p, int(x.si), tid))
    sk = sorted([g for g in got if g[0] == "skill"], key=lambda g: -g[1])
    wk = sorted([g for g in got if g[0] == "weak"], key=lambda g: -g[1])
    if not sk:
        sk = [("skill", 0, "bal", "not in the top group of this season's bench players for any tagged skill: a bit of everything")]
        hits.append((x.p, int(x.si), "bal"))
    rows.append([x.p, int(x.si), [[g[2], g[3]] for g in sk], [[g[2], g[3]] for g in wk], int(bool(x.small))])
# persistence: if a player has a tag one season and qualifies the next, how often does he keep it?
H = pd.DataFrame(hits, columns=["p", "si", "tid"])
Q = X[~X.pts36.isna()][["p", "si"]]
qual = set(zip(Q.p, Q.si)); has = set(zip(H.p, H.si, H.tid))
out = []
for tid, lab, kind, *_ in TAGS:
    pairs = [(a, s) for (a, s, t) in has if t == tid and (a, s + 1) in qual]
    kept = sum((a, s + 1, tid) in has for a, s in pairs)
    base_rate = (H.tid == tid).sum() / len(Q)
    out.append(dict(tag=lab, kind=kind, players_per_season=round((H.tid == tid).sum() / len(SEAS), 1),
                    pairs=len(pairs), kept_next_season=round(kept / max(1, len(pairs)) * 100), base_rate=round(base_rate * 100), lift=round(kept / max(1, len(pairs)) / max(base_rate, 1e-9), 1)))
pairs = [(a, s_) for (a, s_, t) in has if t == "bal" and (a, s_ + 1) in qual]; kept_b = sum((a, s_ + 1, "bal") in has for a, s_ in pairs)
out.append(dict(tag="Balanced, no standout skill", kind="skill", players_per_season=round((H.tid == "bal").sum() / len(SEAS), 1), pairs=len(pairs),
                kept_next_season=round(kept_b / max(1, len(pairs)) * 100), base_rate=round((H.tid == "bal").sum() / len(Q) * 100), lift=None))
KEPT = {t[0]: o["kept_next_season"] for t, o in zip(TAGS, out)}
defs = {t[0]: [t[1], t[2], KEPT[t[0]]] for t in TAGS}
defs["bal"] = ["Balanced, no standout skill", "skill", out[-1]["kept_next_season"]]
json.dump({"defs": defs, "cols": ["p", "si", "skills", "watch", "small"], "rows": rows,
           "note": "Percentiles within each season among bench players with 500+ bench minutes; players with 300-499 bench minutes are placed within that pool and flagged small=1. Third value in defs = % of players with the tag who kept it the next season."},
          open(f"{W}/staging/tags.json", "w"), separators=(",", ":"))
pd.DataFrame(out).to_csv(f"{W}/tags/tag_persistence.csv", index=False)
print(pd.DataFrame(out).to_string(index=False))
print("player-seasons tagged:", len(rows), "size KB", os.path.getsize(f"{W}/staging/tags.json") // 1024)

# fill the Compare view's style stats for 300-499 bench-minute players
CJ = json.load(open(f"{W}/staging/compare.json")); ci = {k: i for i, k in enumerate(CJ["cols"])}
F = X.set_index(["p", "si"])[STYLE]; nfill = 0
for row in CJ["rows"]:
    if row[ci["pts36"]] is None and (row[0], row[1]) in F.index:
        v = F.loc[(row[0], row[1])]
        for c in STYLE:
            if pd.notna(v[c]): row[ci[c]] = round(float(v[c]), 1)
        nfill += 1
CJ["src"] = CJ.get("src", "") + "; 300-499 bench-minute players filled by tags/build_tags.py with the same formulas"
json.dump(CJ, open(f"{W}/staging/compare.json", "w"), separators=(",", ":"))
print("compare.json rows filled:", nfill)
