import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pickle, numpy as np, pandas as pd, scipy.sparse as sp, sys
sys.path.insert(0, 'src')
from style import *
d = pickle.load(open('work/stints.pkl', 'rb')); S, names = d['S'], d['names']; npl = len(names)
shots = pickle.load(open('work/shots.pkl', 'rb')); so, sdf = player_profiles(shots, npl)
print('league zone mix (rim, mid, three):', (so.mean(0)).round(3))
S = S[~S.garbage]
Hm = np.vstack(S.Hidx.values); Am = np.vstack(S.Aidx.values)
obs = []
for off, de, pts, poss in ((Hm, Am, S.pts_h.values, S.poss_h.values), (Am, Hm, S.pts_a.values, S.poss_a.values)):
    ok = poss >= 1; obs.append((off[ok], de[ok], pts[ok]/poss[ok]*100, poss[ok], S.game_id.values[ok]))
Off = np.vstack([o[0] for o in obs]); Def = np.vstack([o[1] for o in obs]); y = np.concatenate([o[2] for o in obs]); w = np.concatenate([o[3] for o in obs]); G = np.concatenate([o[4] for o in obs])
n = len(y); print('obs', n)
sO = lineup_style(so, Off)[:, [0, 2]]      # offense lineup attacks: rim share, three share
sD = lineup_style(sdf, Def)[:, [0, 2]]     # defense lineup allows: rim share, three share
sO = (sO - sO.mean(0)) / sO.std(0); sD = (sD - sD.mean(0)) / sD.std(0)
print('style sd across obs (raw units):', lineup_style(so, Off)[:, [0, 2]].std(0).round(3))
r = np.repeat(np.arange(n), 5)
def mat(cols, vals=None): return sp.csr_matrix((np.ones(5*n) if vals is None else vals, (r, cols)), shape=(n, npl))
Xoff = mat(Off.ravel()); Xdef = mat(Def.ravel())
base = sp.hstack([Xoff, Xdef]).tocsr()
def inter(Xp, s):           # per-player slope on style dim k
    return [Xp.multiply(s[:, k:k+1]).tocsr() for k in range(s.shape[1])]
# offense players' slope on defense-allowed style; defense players' slope on offense style
Xint = sp.hstack(inter(Xoff, sD) + inter(Xdef, sO)).tocsr()
mu = np.average(y, weights=w); LAM = 4000
rng = np.random.default_rng(0); ug = np.unique(G); fold = dict(zip(ug, rng.integers(0, 4, len(ug)))); f = np.array([fold[g] for g in G])
def fit(X, tr, lam_scale):
    Xw = X[tr].T.multiply(w[tr]).tocsr(); A = (Xw @ X[tr]).toarray()
    pen = np.full(X.shape[1], LAM, float); pen[base.shape[1]:] = LAM * lam_scale
    A[np.diag_indices_from(A)] += pen
    return np.linalg.solve(A, Xw @ (y[tr] - mu))
def cv(X, lam_scale):
    err = 0; tot = 0
    for i in range(4):
        tr, te = f != i, f == i; b = fit(X, tr, lam_scale); p = mu + X[te] @ b
        err += np.sum(w[te] * (y[te] - p) ** 2); tot += w[te].sum()
    return err / tot
print('additive only      :', round(cv(base, 1), 2))
Xall = sp.hstack([base, Xint]).tocsr()
for ls in (1, 4, 16, 64):
    print(f'+ style interactions (penalty x{ls:>3}):', round(cv(Xall, ls), 2), flush=True)
