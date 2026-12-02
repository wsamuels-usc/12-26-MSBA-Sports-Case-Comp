import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pickle, numpy as np, scipy.sparse as sp
d = pickle.load(open('work/stints.pkl', 'rb')); S, names = d['S'], d['names']; npl = len(names)
S = S.sort_values(['game_id', 't_start']).reset_index(drop=True)
# time since entry (continuous floor time, resets when off floor and at each period start) and cumulative minutes so far
n_s = len(S); H = np.vstack(S.Hidx.values); A = np.vstack(S.Aidx.values)
since_h = np.zeros((n_s, 5)); since_a = np.zeros((n_s, 5)); tot_h = np.zeros((n_s, 5)); tot_a = np.zeros((n_s, 5))
g = S.game_id.values; per = S.period.values; ts = S.t_start.values; dur = S.dur.values
cur = {}; entry = {}; total = {}
for i in range(n_s):
    if i == 0 or g[i] != g[i-1]: entry = {}; total = {}
    elif per[i] != per[i-1]: entry = {}                    # quarter break resets continuous time
    for arr_s, arr_t, L in ((since_h, tot_h, H[i]), (since_a, tot_a, A[i])):
        pass
    on = set(H[i]) | set(A[i])
    for p in list(entry):
        if p not in on: del entry[p]
    for p in on:
        entry.setdefault(p, ts[i])
    since_h[i] = [(ts[i] - entry[p]) / 60 for p in H[i]]; since_a[i] = [(ts[i] - entry[p]) / 60 for p in A[i]]
    tot_h[i] = [total.get(p, 0) / 60 for p in H[i]]; tot_a[i] = [total.get(p, 0) / 60 for p in A[i]]
    for p in on: total[p] = total.get(p, 0) + dur[i]
S['fs_h'] = since_h.mean(1); S['fs_a'] = since_a.mean(1); S['ft_h'] = tot_h.mean(1); S['ft_a'] = tot_a.mean(1)
S['fsmax_h'] = since_h.max(1); S['fsmax_a'] = since_a.max(1)
print('avg continuous minutes on floor at stint start:', S.fs_h.mean().round(2), '| 90th pct', np.percentile(S.fs_h, 90).round(2))
S = S[~S.garbage]
Hm = np.vstack(S.Hidx.values); Am = np.vstack(S.Aidx.values); obs = []
for off, de, pts, poss, fo, fd, to, td in ((Hm, Am, S.pts_h.values, S.poss_h.values, S.fs_h.values, S.fs_a.values, S.ft_h.values, S.ft_a.values),
                                            (Am, Hm, S.pts_a.values, S.poss_a.values, S.fs_a.values, S.fs_h.values, S.ft_a.values, S.ft_h.values)):
    ok = poss >= 1; obs.append((off[ok], de[ok], pts[ok]/poss[ok]*100, poss[ok], S.game_id.values[ok], fo[ok], fd[ok], to[ok], td[ok]))
Off = np.vstack([o[0] for o in obs]); Def = np.vstack([o[1] for o in obs]); y = np.concatenate([o[2] for o in obs]); w = np.concatenate([o[3] for o in obs]); G = np.concatenate([o[4] for o in obs])
fo, fd, to, td = [np.concatenate([o[k] for o in obs]) for k in (5, 6, 7, 8)]; n = len(y)
r = np.repeat(np.arange(n), 5)
X = sp.hstack([sp.csr_matrix((np.ones(5*n), (r, Off.ravel())), shape=(n, npl)), sp.csr_matrix((np.ones(5*n), (r, Def.ravel())), shape=(n, npl))]).tocsr()
mu = np.average(y, weights=w); LAM = 4000
rng = np.random.default_rng(0); ug = np.unique(G); fold = dict(zip(ug, rng.integers(0, 4, len(ug)))); f = np.array([fold[g] for g in G])
def cv(Z):
    Xf = sp.hstack([X, sp.csr_matrix(Z)]).tocsr() if Z is not None else X
    pen = np.full(Xf.shape[1], LAM, float); pen[2*npl:] = 1e-6
    err = tw = 0; cs = []
    for i in range(4):
        tr, te = f != i, f == i
        Xw = Xf[tr].T.multiply(w[tr]).tocsr(); A_ = (Xw @ Xf[tr]).toarray(); A_[np.diag_indices_from(A_)] += pen
        b = np.linalg.solve(A_, Xw @ (y[tr] - mu)); cs.append(b[2*npl:])
        err += np.sum(w[te] * (y[te] - mu - Xf[te] @ b) ** 2); tw += w[te].sum()
    return err / tw, np.mean(cs, 0) if Z is not None else None
base, _ = cv(None); print('additive:', round(base, 2))
for label, Z in (('continuous minutes since entry (own, opp)', np.column_stack([fo, fd])),
                 ('minutes played so far (own, opp)', np.column_stack([to, td])),
                 ('both', np.column_stack([fo, fd, to, td]))):
    m, c = cv(Z); print(f'+ {label}: {m:.2f}  (delta {m-base:+.2f}) coefs per minute (pts/100):', np.round(c, 3))
