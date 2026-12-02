import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pickle, numpy as np, pandas as pd, scipy.sparse as sp, sys
sys.path.insert(0, 'src')
d = pickle.load(open('work/stints.pkl', 'rb')); S, names = d['S'], d['names']; npl = len(names)
P = pickle.load(open('work/players.pkl', 'rb')); orp = P.orapm.values; drp = P.drapm.values   # drapm = -def coefficient
S = S[~S.garbage]; Hm = np.vstack(S.Hidx.values); Am = np.vstack(S.Aidx.values)
obs = []
for off, de, pts, poss in ((Hm, Am, S.pts_h.values, S.poss_h.values), (Am, Hm, S.pts_a.values, S.poss_a.values)):
    ok = poss >= 1; obs.append((off[ok], de[ok], pts[ok]/poss[ok]*100, poss[ok], S.game_id.values[ok]))
Off = np.vstack([o[0] for o in obs]); Def = np.vstack([o[1] for o in obs]); y = np.concatenate([o[2] for o in obs]); w = np.concatenate([o[3] for o in obs]); G = np.concatenate([o[4] for o in obs]); n = len(y)
res_stint = None
# (2) head-to-head pairs: do specific player-vs-player matchups carry residual signal beyond chance?
off_sum = orp[Off].sum(1); def_sum = -drp[Def].sum(1)
res_stint = y - np.average(y, weights=w) - off_sum - def_sum
rows = []
for k in range(5):
    for j in range(5):
        rows.append(pd.DataFrame({'p': Off[:, k], 'q': Def[:, j], 'r': res_stint, 'w': w}))
pr = pd.concat(rows); pr['wr'] = pr.w * pr.r
g = pr.groupby(['p', 'q']).agg(w=('w', 'sum'), wr=('wr', 'sum'), cnt=('w', 'size'))
g = g[g.w >= 150]; g['mean'] = g.wr / g.w
# sampling sd of a weighted mean of pts/100 with per-poss sd ~ 114 (pts/100 per single possession)
se = 114.0 / np.sqrt(g.w)
print('pairs with >=150 shared possessions:', len(g))
print('observed var of pair residual means:', round(g['mean'].var(), 2), '| expected from pure noise:', round((se**2).mean(), 2))
tau2 = max(g['mean'].var() - (se**2).mean(), 0); print('implied true matchup sd (pts/100):', round(np.sqrt(tau2), 2))
