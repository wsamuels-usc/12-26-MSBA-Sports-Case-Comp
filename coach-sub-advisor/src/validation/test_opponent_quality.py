import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pickle, numpy as np, scipy.sparse as sp
d = pickle.load(open('work/stints.pkl', 'rb')); S, names = d['S'], d['names']; npl = len(names)
S = S[~S.garbage]; Hm = np.vstack(S.Hidx.values); Am = np.vstack(S.Aidx.values)
obs = []
for off, de, pts, poss in ((Hm, Am, S.pts_h.values, S.poss_h.values), (Am, Hm, S.pts_a.values, S.poss_a.values)):
    ok = poss >= 1; obs.append((off[ok], de[ok], pts[ok]/poss[ok]*100, poss[ok], S.game_id.values[ok]))
Off = np.vstack([o[0] for o in obs]); Def = np.vstack([o[1] for o in obs]); y = np.concatenate([o[2] for o in obs]); w = np.concatenate([o[3] for o in obs]); G = np.concatenate([o[4] for o in obs]); n = len(y)
r = np.repeat(np.arange(n), 5)
X = sp.hstack([sp.csr_matrix((np.ones(5*n), (r, Off.ravel())), shape=(n, npl)), sp.csr_matrix((np.ones(5*n), (r, Def.ravel())), shape=(n, npl))]).tocsr()
mu = np.average(y, weights=w); LAM = 4000
rng = np.random.default_rng(0); ug = np.unique(G); fold = dict(zip(ug, rng.integers(0, 4, len(ug)))); f = np.array([fold[g] for g in G])
tot_add = tot_int = tw = 0
coefs = []
for i in range(4):
    tr, te = f != i, f == i
    Xw = X[tr].T.multiply(w[tr]).tocsr(); A = (Xw @ X[tr]).toarray(); A[np.diag_indices_from(A)] += LAM
    b = np.linalg.solve(A, Xw @ (y[tr] - mu))
    pred_tr = X[tr] @ b; pred_te = X[te] @ b                     # fold-trained credits (no leakage)
    oc = lambda idx, sel: (X[sel][:, :npl] @ b[:npl]); dc = lambda idx, sel: (X[sel][:, npl:] @ b[npl:])
    # quality of the opposing lineup measured by the fold's own coefficients
    def feats(sel):
        offc = X[sel][:, :npl] @ b[:npl]; defc = X[sel][:, npl:] @ b[npl:]       # credit of offense lineup, credit of defense lineup (pts allowed)
        oppdef_q = -defc; oppoff_q = None
        return offc, defc
    offc_tr, defc_tr = feats(tr); offc_te, defc_te = feats(te)
    # opposing quality: for a row, 'defc' is the defense lineup's pts-allowed credit, 'offc' the offense's credit
    zs = lambda a, ref: (a - ref.mean()) / ref.std()
    def cols(offc, defc, ref_o, ref_d):
        return np.column_stack([offc * zs(-defc, -ref_d), -defc * zs(offc, ref_o)])   # off credit x opp defense quality; def credit x opp offense quality
    Ztr = cols(offc_tr, defc_tr, offc_tr, defc_tr); Zte = cols(offc_te, defc_te, offc_tr, defc_tr)
    res_tr = y[tr] - mu - pred_tr; W = np.sqrt(w[tr])[:, None]
    c, *_ = np.linalg.lstsq(Ztr * W, res_tr * W[:, 0], rcond=None); coefs.append(c)
    e_add = np.sum(w[te] * (y[te] - mu - pred_te) ** 2); e_int = np.sum(w[te] * (y[te] - mu - pred_te - Zte @ c) ** 2)
    tot_add += e_add; tot_int += e_int; tw += w[te].sum()
print('out-of-fold weighted MSE: additive', round(tot_add / tw, 2), '| + opponent-quality scaling', round(tot_int / tw, 2))
print('fold-wise scaling coefficients (off x oppDef, def x oppOff):', np.round(coefs, 3).tolist())
