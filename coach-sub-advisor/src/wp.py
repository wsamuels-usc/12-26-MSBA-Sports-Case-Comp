"""Win-probability model and Leverage Index (LI)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

def _feat(m, t, ot):
    t = np.clip(t, 0, None); z = m / np.sqrt(t + 1.0)
    return np.column_stack([z, m, ot * z, np.sign(m) * np.log1p(np.abs(m)) * (t < 300)])

class WPModel:
    def fit(self, m, t, ot, y, C=10.0):
        self.lr = LogisticRegression(C=C, max_iter=500).fit(_feat(m, t, ot), y); return self
    def predict(self, m, t, ot):
        return self.lr.predict_proba(_feat(np.asarray(m, float), np.asarray(t, float), np.asarray(ot, float)))[:, 1]

def cv_report(m, t, ot, y, groups, n=5):
    """Out-of-fold log-loss, Brier score, and calibration table (grouped by game)."""
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n).split(m, y, groups):
        p[te] = WPModel().fit(m[tr], t[tr], ot[tr], y[tr]).predict(m[te], t[te], ot[te])
    eps = 1e-9
    ll = -np.mean(y*np.log(p+eps) + (1-y)*np.log(1-p+eps)); br = np.mean((p-y)**2)
    cal = pd.DataFrame({'p': p, 'y': y}); cal['bin'] = pd.cut(cal.p, np.linspace(0, 1, 11))
    cal = cal.groupby('bin', observed=True).agg(pred=('p', 'mean'), actual=('y', 'mean'), n=('y', 'size'))
    return ll, br, cal

# points-swing distribution of one possession (signed; ~half possessions go each way)
_X = np.array([-3, -2, -1, 0, 1, 2, 3]); _P = np.array([.06, .165, .025, .5, .025, .165, .06])
POSS_SEC = 14.0

def li_raw(model, m, t, ot):
    """Expected |change in home win prob| over the next possession at state (m, t)."""
    base = model.predict(m, t, ot); out = np.zeros(len(m))
    for x, p in zip(_X, _P):
        if x == 0: continue
        out += p * np.abs(model.predict(m + x, np.clip(t - POSS_SEC, 0, None), ot) - base)
    return out
