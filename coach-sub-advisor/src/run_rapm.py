import pickle, numpy as np, pandas as pd
from rapm import *
d = pickle.load(open('work/stints.pkl', 'rb')); S, names = d['S'], d['names']; npl = len(names)
print('players', npl, '| stints', len(S))
X, y, w, li, G = build_obs(S, npl)
print('obs', X.shape, 'weighted mean pts/100 =', round(np.average(y, weights=w), 2))
lams = [250, 500, 1000, 2000, 4000, 8000, 16000]
cv = cv_lambda(X, y, w, G, lams)
for k, v in cv.items(): print(f' lambda={k:>6}: held-out weighted MSE = {v:.2f}')
best = min(cv, key=cv.get); print('best lambda', best)
pickle.dump(dict(cv=cv, best=best), open('work/cv.pkl', 'wb'))
