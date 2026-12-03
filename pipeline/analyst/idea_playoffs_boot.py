"""Bootstrap (resampling players) CIs for the playoff translation slope and mean gap."""
import os
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
X = pd.read_pickle(f"{W}/analyst/cache/playoff_x.pkl"); rng = np.random.default_rng(7)
def wslope(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w); return np.average((x-mx)*(y-my), weights=w)/np.average((x-mx)**2, weights=w)
out = {}
for role in ["bench", "starter"]:
    E = X[(X.role == role) & (X.min_all >= 500) & (X.po_poss >= 100)].reset_index(drop=True)
    gi = E.groupby("player").indices; keys = list(gi)
    sl, gap = [], []
    for _ in range(1000):
        idx = np.concatenate([gi[k] for k in rng.choice(keys, len(keys))]); S = E.iloc[idx]
        sl.append(wslope(S.rating, S.po_resid100, S.po_poss)); gap.append(np.average(S.po_resid100 - S.rating, weights=S.po_poss))
    out[role] = {"slope_ci90": np.percentile(sl, [5, 95]).round(2).tolist(), "gap_ci90": np.percentile(gap, [5, 95]).round(2).tolist()}
print(out); json.dump(out, open(f"{W}/analyst/res_playoffs_boot.json", "w"))
