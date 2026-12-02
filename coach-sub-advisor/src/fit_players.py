"""Fit standard + leverage-weighted RAPM and build the league-wide player table."""
import pickle, numpy as np, pandas as pd
from rapm import *
d = pickle.load(open('work/stints.pkl', 'rb')); S, names = d['S'], d['names']; npl = len(names)
LAM = pickle.load(open('work/cv.pkl', 'rb'))['best']
X, y, w, li, G = build_obs(S, npl)
std = fit_rapm(X, y, w, LAM, npl)
# leverage-weighted: weight possessions by LI (clipped), renormalised so total weight is unchanged
lw_w = w * np.clip(li, 0.25, 4.0); lw_w *= w.sum() / lw_w.sum()
lw = fit_rapm(X, y, lw_w, LAM, npl)

# possessions on offense / defense per player (non-garbage) and team assignment
poss_off = np.asarray(X[:, :npl].T @ w).ravel(); poss_def = np.asarray(X[:, npl:].T @ w).ravel()
# primary team = team with most stints
H = np.vstack(S.Hidx.values); A = np.vstack(S.Aidx.values)
tp = pd.concat([pd.DataFrame({'p': H.ravel(), 'team': np.repeat(S.home.values, 5)}),
                pd.DataFrame({'p': A.ravel(), 'team': np.repeat(S.away.values, 5)})])
tc = tp.groupby(['p', 'team']).size().reset_index(name='n')
primary = tc.sort_values('n').groupby('p').tail(1).set_index('p').team
teams_all = tc.groupby('p').apply(lambda x: ','.join(x.sort_values('n', ascending=False).team))
P = pd.DataFrame({'player': names, 'team': primary.reindex(range(npl)).values, 'teams': teams_all.reindex(range(npl)).values,
                  'poss_on': (poss_off + poss_def) / 2,
                  'orapm': std['orapm'], 'drapm': std['drapm'], 'rapm': std['net'], 'rapm_sd': std['sd_net'],
                  'lw_orapm': lw['orapm'], 'lw_drapm': lw['drapm'], 'lw_rapm': lw['net'], 'lw_rapm_sd': lw['sd_net']})
P['lam'] = LAM
pickle.dump(P, open('work/players.pkl', 'wb'))
if __name__ == '__main__':
    pd.set_option('display.width', 220)
    Q = P[P.poss_on >= 1500].sort_values('rapm', ascending=False)
    print('--- league top 12 by RAPM (>=1500 poss) ---'); print(Q.head(12)[['player','team','poss_on','orapm','drapm','rapm','rapm_sd']].round(2).to_string(index=False))
    print('--- league bottom 5 ---'); print(Q.tail(5)[['player','team','poss_on','rapm']].round(2).to_string(index=False))
    B = P[P.teams.fillna('').str.contains('BOS')].sort_values('poss_on', ascending=False)
    print('--- Celtics ---'); print(B.head(14)[['player','poss_on','orapm','drapm','rapm','rapm_sd','lw_rapm','lw_rapm_sd']].round(2).to_string(index=False))
    print('RAPM sd median among >=1500 poss:', Q.rapm_sd.median().round(2), '| spread (sd of rapm):', Q.rapm.std().round(2))
