"""Ridge adjusted plus-minus (offense/defense split) with posterior uncertainty and a leverage-weighted variant."""
import numpy as np, pandas as pd, scipy.sparse as sp

def build_obs(S, npl, drop_garbage=True, min_poss=1.0):
    """Two observations per stint: home offense vs away defense, and away offense vs home defense."""
    S = S[~S.garbage] if drop_garbage else S
    rows, cols, y, w, li, gid, team_off = [], [], [], [], [], [], []
    Hm = np.vstack(S.Hidx.values); Am = np.vstack(S.Aidx.values)
    r = 0; blocks = []
    for off_pl, def_pl, pts, poss in ((Hm, Am, S.pts_h.values, S.poss_h.values), (Am, Hm, S.pts_a.values, S.poss_a.values)):
        ok = poss >= min_poss
        idx = np.where(ok)[0]
        k = len(idx)
        rr = np.repeat(np.arange(k), 5)
        c_off = off_pl[idx].ravel(); c_def = def_pl[idx].ravel() + npl
        blocks.append((rr, c_off, c_def, pts[idx] / poss[idx] * 100.0, poss[idx], S.li.values[idx], S.game_id.values[idx]))
    parts = []; off = 0
    Xr, Xc, Y, W, LI, G = [], [], [], [], [], []
    for rr, c_off, c_def, yy, ww, ll, gg in blocks:
        Xr += [rr + off, rr + off]; Xc += [c_off, c_def]; Y.append(yy); W.append(ww); LI.append(ll); G.append(gg); off += len(yy)
    Xr = np.concatenate(Xr); Xc = np.concatenate(Xc)
    X = sp.csr_matrix((np.ones(len(Xr)), (Xr, Xc)), shape=(off, 2*npl))
    return X, np.concatenate(Y), np.concatenate(W), np.concatenate(LI), np.concatenate(G)

def solve(X, y, w, lam):
    mu = np.average(y, weights=w)
    Xw = X.T.multiply(w).tocsr()
    A = (Xw @ X).toarray() + lam * np.eye(X.shape[1])
    b = Xw @ (y - mu)
    Ainv = np.linalg.inv(A)
    beta = Ainv @ b
    return beta, Ainv, mu

def cv_lambda(X, y, w, G, lams, k=5, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(G); fold = dict(zip(ug, rng.integers(0, k, len(ug))))
    f = np.array([fold[g] for g in G]); res = {}
    for lam in lams:
        err = 0.0; tot = 0.0
        for i in range(k):
            tr, te = f != i, f == i
            beta, _, mu = solve(X[tr], y[tr], w[tr], lam)
            pred = mu + X[te] @ beta
            err += np.sum(w[te] * (y[te] - pred) ** 2); tot += w[te].sum()
        res[lam] = err / tot
    return res

def fit_rapm(X, y, w, lam, npl):
    beta, Ainv, mu = solve(X, y, w, lam)
    resid = y - mu - X @ beta
    sig2 = np.sum(w * resid ** 2) / len(y)
    off, de = beta[:npl], beta[npl:]
    var_off = sig2 * np.diag(Ainv)[:npl]; var_def = sig2 * np.diag(Ainv)[npl:]
    cov = sig2 * Ainv[np.arange(npl), np.arange(npl) + npl]
    net = off - de; var_net = var_off + var_def - 2 * cov
    return dict(orapm=off, drapm=-de, net=net, sd_off=np.sqrt(var_off), sd_def=np.sqrt(var_def), sd_net=np.sqrt(np.clip(var_net, 0, None)), mu=mu)
