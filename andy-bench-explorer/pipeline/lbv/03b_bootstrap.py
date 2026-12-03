"""Step 3b (optional cross-check). Game-bootstrap of the RAPM fit, Will's method: resample games with replacement
(all window seasons), refit at the chosen lambda with the same fixed prior. Captures sampling noise only (not the
uncertainty the ridge prior itself represents), so these ranges are narrower than the posterior ranges of step 3.

Usage: python3 03b_bootstrap.py [n_draws=100]   -> tmp/boot_<season>.pkl = {"players", "o": (B,k) float32, "d": (B,k) float32}
"""
import sys, importlib
import numpy as np
from common import *
R = importlib.import_module("03_rapm")

if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    rapm = load("rapm.pkl")
    for si, s in enumerate(SEASONS):
        win = [(age, SEASONS[si - age]) for age in (0, 1, 2) if si - age >= 0]
        rows = R.window_rows(win); players = rapm[s]["players"]; k = len(players)
        X = R.design(rows, players, len(win)); ncol = X.shape[1]; w = rows.w.values; y = rows.y.values
        pen = np.r_[np.ones(2 * k), np.zeros(ncol - 2 * k)]
        pv = R.prior_vec(players, rapm[SEASONS[si - 1]] if si else None, ncol)
        ug, gi = np.unique(rows.game_id.values, return_inverse=True); rng = np.random.default_rng(100 + si)
        O = np.zeros((B, k), np.float32); D = np.zeros((B, k), np.float32)
        for b in range(B):
            mult = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[gi]
            A, b0 = R.gram(X, w * mult, y); beta = R.solve(A, b0, rapm[s]["lambda"], pen, pv)
            O[b] = beta[:k]; D[b] = -beta[k:2 * k]
        save({"players": players, "o": O, "d": D}, f"boot_{s}.pkl")
        print(s, "done", flush=True)
