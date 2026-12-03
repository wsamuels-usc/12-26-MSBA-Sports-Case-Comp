"""Impact ratings with garbage time removed (Cleaning the Glass rule), same model as confidence.py
(season + 5 prior seasons weighted 0.75/yr, ridge lambda 3000, posterior sd).
Garbage time = 4th quarter, margin >= 25 with 12:00-9:01 left, >= 20 with 9:00-6:01, >= 10 with 6:00 or less,
AND at most 2 of the game's starters (both teams combined) on the floor. Judged at the start of each lineup stretch.
Output: out/season_ratings_nogt.pkl, gt/gt_share.csv"""
import os, sys, math, pickle, numpy as np, pandas as pd
W = os.environ.get("BENCH_WORK", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(W)
SCRIPTS = os.environ.get("BENCH_SCRIPTS", os.path.join(W, "scripts"))
def is_gt(seg, st):
    q4 = seg.period.values == 4
    tl = 720 - (seg.g0.values - 2160)
    m = np.abs(seg.m0.values)
    thr = np.where(tl > 540, 25, np.where(tl > 360, 20, 10))
    H = seg[["h1","h2","h3","h4","h5"]].values; A = seg[["a1","a2","a3","a4","a5"]].values
    ns = np.array([sum(p in st.get((g, "h"), ()) for p in h) + sum(p in st.get((g, "a"), ()) for p in a) for g, h, a in zip(seg.game_id.values, H, A)])
    return q4 & (m >= thr) & (ns <= 2)
share = []
src = open(os.path.join(SCRIPTS, "rapm_multi.py")).read().split("LAM = 3000")[0]
src = src.replace('d = pickle.load(open(f, "rb")); S[d["info"]["season"]] = d',
  'd = pickle.load(open(f, "rb")); g = is_gt(d["seg"], d["starters"]); share.append((d["info"]["season"], float((d["seg"].dur.values*g).sum()/d["seg"].dur.sum()), int(g.sum()))); d["seg"] = d["seg"][~g]; S[d["info"]["season"]] = d')
sys.argv = ["rapm_multi.py", "seasons", "out"]
exec(src)
print(share, flush=True)
pd.DataFrame(share, columns=["season", "gt_time_share", "gt_segments"]).to_csv("gt/gt_share.csv", index=False)
LAM = 3000
NORM = {s: normal([s]) for s in seasons}
out = {}
for j, s in enumerate(seasons):
    sel = seasons[max(0, j-5):j+1]
    Am = sum(NORM[x][0]*(0.75**(j - seasons.index(x))) for x in sel); b = sum(NORM[x][1]*(0.75**(j - seasons.index(x))) for x in sel)
    R = Am + LAM*np.diag(pen) + 1e-6*np.eye(K); Rinv = np.linalg.inv(R); beta = Rinv@b
    res = 0; n = 0
    for x in sel:
        ws = 0.75**(j - seasons.index(x))
        for cols, y, w in OBS[x]:
            pred = beta[np.where(cols >= 0, cols, 0)].sum(1) - np.where(cols[:, 11] < 0, beta[0], 0)
            res += (ws*w*(y/w - pred)**2).sum(); n += len(w)
    sig2 = res/(n - 2*P)
    net = beta[:P] - beta[P:2*P]
    var = sig2*(np.diag(Rinv)[:P] + np.diag(Rinv)[P:2*P] - 2*Rinv[np.arange(P), P + np.arange(P)])
    out[s] = pd.DataFrame({"net": net, "sd": np.sqrt(var), "o": beta[:P], "d": -beta[P:2*P]}, index=players)
    print("rated", s, flush=True)
pickle.dump(out, open("out/season_ratings_nogt.pkl", "wb"))
print("done", flush=True)
