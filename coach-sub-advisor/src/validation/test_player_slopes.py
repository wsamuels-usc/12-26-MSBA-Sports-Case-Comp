import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pickle, numpy as np, scipy.sparse as sp
d = pickle.load(open('work/stints.pkl', 'rb')); S, names = d['S'], d['names']; npl = len(names)
P = pickle.load(open('work/players.pkl', 'rb')); net = P.rapm.values
S = S[~S.garbage]; Hm = np.vstack(S.Hidx.values); Am = np.vstack(S.Aidx.values); obs = []
for off, de, pts, poss in ((Hm, Am, S.pts_h.values, S.poss_h.values), (Am, Hm, S.pts_a.values, S.poss_a.values)):
    ok = poss >= 1; obs.append((off[ok], de[ok], pts[ok]/poss[ok]*100, poss[ok], S.game_id.values[ok]))
Off = np.vstack([o[0] for o in obs]); Def = np.vstack([o[1] for o in obs]); y = np.concatenate([o[2] for o in obs]); w = np.concatenate([o[3] for o in obs]); G = np.concatenate([o[4] for o in obs]); n = len(y)
r = np.repeat(np.arange(n), 5)
M = lambda idx: sp.csr_matrix((np.ones(5*n), (r, idx.ravel())), shape=(n, npl))
Xoff, Xdef = M(Off), M(Def); base = sp.hstack([Xoff, Xdef]).tocsr()
zs = lambda a: (a - a.mean()) / a.std()
mu = np.average(y, weights=w); LAM = 4000
rng = np.random.default_rng(0); ug = np.unique(G); fold = dict(zip(ug, rng.integers(0, 4, len(ug)))); f = np.array([fold[g] for g in G])
# cross-fitted opposing-unit quality: rating for fold i rows comes from a model that never saw fold i
net_cf = np.zeros(n); qD = np.zeros(n); qO = np.zeros(n)
for i in range(4):
    tr, te = f != i, f == i
    Xw = base[tr].T.multiply(w[tr]).tocsr(); A = (Xw @ base[tr]).toarray(); A[np.diag_indices_from(A)] += LAM
    b = np.linalg.solve(A, Xw @ (y[tr] - mu)); orat = b[:npl]; drat = -b[npl:]; rating = orat + drat
    qD[te] = rating[Def[te]].sum(1); qO[te] = rating[Off[te]].sum(1)
qD, qO = zs(qD), zs(qO)
Xint = sp.hstack([Xoff.multiply(qD[:, None]), Xdef.multiply(qO[:, None])]).tocsr()
def cv(X, scale):
    pen = np.full(X.shape[1], LAM, float); pen[base.shape[1]:] = LAM * scale; err = tw = 0
    for i in range(4):
        tr, te = f != i, f == i; Xw = X[tr].T.multiply(w[tr]).tocsr(); A = (Xw @ X[tr]).toarray(); A[np.diag_indices_from(A)] += pen
        b = np.linalg.solve(A, Xw @ (y[tr] - mu)); err += np.sum(w[te] * (y[te] - mu - X[te] @ b) ** 2); tw += w[te].sum()
    return err / tw
print('additive:', round(cv(base, 1), 2))
Xall = sp.hstack([base, Xint]).tocsr()
for s in (0.5, 1, 4, 16): print(f'+ per-player slope on opposing-unit quality (penalty x{s}):', round(cv(Xall, s), 2), flush=True)
