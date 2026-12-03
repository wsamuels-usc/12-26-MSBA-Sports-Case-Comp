"""Multi-season offense/defense RAPM and history-window test.
Usage: python3 rapm_multi.py <seasons_dir> <out_dir>"""
import pickle, glob, os, sys, time, json, numpy as np, pandas as pd
SD, OD = sys.argv[1], sys.argv[2]; t0 = time.time()
H = ["h1","h2","h3","h4","h5"]; A = ["a1","a2","a3","a4","a5"]
S = {}
for f in sorted(glob.glob(os.path.join(SD, "*.pkl"))):
    d = pickle.load(open(f, "rb")); S[d["info"]["season"]] = d
seasons = sorted(S); NS = len(seasons); sidx = {s: i for i, s in enumerate(seasons)}
players = sorted(set().union(*[set(pd.unique(S[s]["seg"][H + A].values.ravel())) for s in seasons])); pid = {p: i for i, p in enumerate(players)}; P = len(players)
K = 2*P + 2*NS
print(f"{NS} seasons, {P} players, K={K}", flush=True)
# observation arrays per season: (cols[12], y=100*pts, w=poss)
OBS = {}
for s in seasons:
    seg = S[s]["seg"]; i = sidx[s]
    IH = np.column_stack([seg[c].map(pid).values for c in H]); IA = np.column_stack([seg[c].map(pid).values for c in A])
    o = []
    for off, de, pts, poss, home in ((IH, IA, seg.dh.values, seg.ph.values, 1), (IA, IH, seg.da.values, seg.pa.values, 0)):
        ok = poss > 0
        cols = np.column_stack([off[ok], P + de[ok], np.full(ok.sum(), 2*P + i), np.full(ok.sum(), 2*P + NS + i if home else -1)])
        o.append((cols, 100.0*pts[ok], poss[ok].astype(float)))
    OBS[s] = o
def normal(sel, wts=None):
    Am = np.zeros(K*K); b = np.zeros(K)
    for s in sel:
        ws = 1.0 if wts is None else wts[s]
        for cols, y, w in OBS[s]:
            for st in range(0, len(w), 150000):
                c = cols[st:st+150000]; yy = y[st:st+150000]; ww = w[st:st+150000]*ws
                valid = c >= 0; k = c.shape[1]
                r = np.repeat(c, k, axis=1).ravel(); cc = np.tile(c, (1, k)).ravel(); wv = np.repeat(ww, k*k)
                m = (r >= 0) & (cc >= 0)
                Am += np.bincount(r[m]*K + cc[m], weights=wv[m], minlength=K*K)
                b += np.bincount(c[valid], weights=np.repeat(yy*ws, k).reshape(-1, k)[valid], minlength=K)
    return Am.reshape(K, K), b
pen = np.r_[np.ones(2*P), np.zeros(2*NS)]
def solve(Am, b, lam, prior=None):
    R = Am + lam*np.diag(pen) + 1e-6*np.eye(K)
    rhs = b + (lam*np.r_[prior, np.zeros(2*NS)] if prior is not None else 0)
    return np.linalg.solve(R, rhs)
def score(beta, s):
    """weighted MSE reduction (per-100 scale) on season s vs intercept-only, intercepts refit on s"""
    num = den = base = 0.0; preds = []; ys = []; ws = []
    for cols, y, w in OBS[s]:
        pe = beta[np.clip(cols[:, :2*5], 0, None)].sum(1) if False else beta[cols[:, :10]].sum(1)
        preds.append(pe); ys.append(y/w); ws.append(w)
    pe = np.concatenate(preds); yy = np.concatenate(ys); ww = np.concatenate(ws)
    home = np.concatenate([np.ones(len(OBS[s][0][2])), np.zeros(len(OBS[s][1][2]))])
    def fit_int(x):  # intercept + home edge on target season
        Xm = np.column_stack([np.ones_like(home), home]); r = yy - x
        cf = np.linalg.solve((Xm*ww[:, None]).T@Xm, (Xm*ww[:, None]).T@r); return Xm@cf
    e1 = yy - pe - fit_int(pe); e0 = yy - fit_int(np.zeros_like(pe))
    return float((ww*e0**2).sum()/ww.sum() - (ww*e1**2).sum()/ww.sum())
LAM = 3000
res = []
for T in ["2022-23", "2023-24", "2024-25"]:
    ti = seasons.index(T)
    for k in [1, 2, 3, 5, 8, 10]:
        if ti - k < 0: continue
        tr = seasons[ti-k:ti]
        Am, b = normal(tr); beta = solve(Am, b, LAM)
        res.append({"target": T, "k": k, "weighting": "equal", "gain": round(score(beta, T), 2)})
        if k >= 3:
            wts = {s: 0.75**(ti - 1 - seasons.index(s)) for s in tr}
            Am, b = normal(tr, wts); beta = solve(Am, b, LAM)
            res.append({"target": T, "k": k, "weighting": "decay 0.75/yr", "gain": round(score(beta, T), 2)})
        print(res[-1], f"{time.time()-t0:.0f}s", flush=True)
R = pd.DataFrame(res); print(R.pivot_table(index=["k"], columns=["weighting","target"], values="gain").to_string(), flush=True)
R.to_csv(os.path.join(OD, "history_window_test.csv"), index=False)
# ---- ratings for the dashboard: pooled (all seasons, decay-free) and per-season with prior from previous seasons ----
Am_all, b_all = normal(seasons); beta_all = solve(Am_all, b_all, LAM)
pooled = pd.DataFrame({"o": beta_all[:P], "d": -beta_all[P:2*P]}, index=players); pooled["net"] = pooled.o + pooled.d
season_rat = {}; plain_rat = {}; NORM = {}
for s in seasons: NORM[s] = normal([s])
for j, s in enumerate(seasons):
    Am_s, b_s = NORM[s]
    plain = solve(Am_s, b_s, LAM)
    if j == 0: prior = np.zeros(2*P)
    else:
        prev = seasons[max(0, j-5):j]
        Ap = sum(NORM[x][0]*(0.75**(j-1-seasons.index(x))) for x in prev); bp = sum(NORM[x][1]*(0.75**(j-1-seasons.index(x))) for x in prev)
        prior = solve(Ap, bp, LAM)[:2*P]
    bs = solve(Am_s, b_s, LAM, prior)
    Rinv_diag = None
    season_rat[s] = pd.DataFrame({"o": bs[:P], "d": -bs[P:2*P]}, index=players); season_rat[s]["net"] = season_rat[s].o + season_rat[s].d
    plain_rat[s] = pd.DataFrame({"o": plain[:P], "d": -plain[P:2*P]}, index=players); plain_rat[s]["net"] = plain_rat[s].o + plain_rat[s].d
    print("rated", s, f"{time.time()-t0:.0f}s", flush=True)
pickle.dump({"players": players, "pooled": pooled, "season": season_rat, "plain": plain_rat, "seasons": seasons}, open(os.path.join(OD, "ratings.pkl"), "wb"))
print("done", f"{time.time()-t0:.0f}s", flush=True)
