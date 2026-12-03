"""How many bench players can we call above/below average with confidence: one season vs. season + discounted history."""
import pickle, numpy as np, pandas as pd, sys, math
sys.argv = ["rapm_multi.py", "seasons", "out"]
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rapm_multi.py")).read().split("LAM = 3000")[0]
exec(src)
LAM = 3000
M = pd.read_csv("out/bench_metrics_by_season.csv")
phi = lambda z: 0.5*(1 + math.erf(z/math.sqrt(2)))
rows = []
NORM = {s: normal([s]) for s in seasons}
out = {}
for j, s in enumerate(seasons):
    pass
    for label, sel in (("one season", [s]), ("season + 5 prior seasons (0.75/yr)", seasons[max(0, j-5):j+1])):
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
        e = M[(M.season == s) & (M["min"] >= 500)].player
        ii = [pid[p] for p in e]
        ch = np.array([phi(net[i]/math.sqrt(var[i])) for i in ii])
        rows.append({"season": s, "model": label, "players": len(ii), "confident_75": int(((ch >= .75) | (ch <= .25)).sum()), "confident_90": int(((ch >= .9) | (ch <= .1)).sum()),
                     "median_sd": round(float(np.median(np.sqrt(var[ii]))), 2)})
        if label != "one season": out[s] = pd.DataFrame({"net": net, "sd": np.sqrt(var), "o": beta[:P], "d": -beta[P:2*P]}, index=players)
    print(rows[-2], rows[-1], flush=True)
pd.DataFrame(rows).to_csv("out/confidence_test.csv", index=False)
pickle.dump(out, open("out/season_ratings_with_sd.pkl", "wb"))
