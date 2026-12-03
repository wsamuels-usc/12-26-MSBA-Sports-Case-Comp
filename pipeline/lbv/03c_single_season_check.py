"""Step 3c (optional Q&A check). Does the 3-season prior chain predict better than a plain single-season RAPM (prior 0)?
Same held-out current-season possessions (5 folds by game) for both, 2023-24. Prints CV MSE for each lambda."""
import importlib, numpy as np
from common import *
R = importlib.import_module("03_rapm")

if __name__ == "__main__":
    si = SEASONS.index("2023-24"); rapm = load("rapm.pkl"); out = {}
    for name, ages in (("single-season, prior 0", (0,)), ("3-season decay, prior = previous estimate", (0, 1, 2))):
        win = [(a, SEASONS[si - a]) for a in ages]; rows = R.window_rows(win); players = sorted(set(rows[OFF + DEF].values.ravel())); k = len(players)
        X = R.design(rows, players, len(win)); ncol = X.shape[1]; w = rows.w.values; y = rows.y.values; pen = np.r_[np.ones(2 * k), np.zeros(ncol - 2 * k)]
        pv = R.prior_vec(players, rapm[SEASONS[si - 1]] if len(ages) > 1 else None, ncol)
        cur = rows.age.values == 0; g = rows.game_id.values
        cg = np.unique(g[cur]); rng = np.random.default_rng(7); fo = dict(zip(rng.permutation(cg), np.arange(len(cg)) % 5))
        fold = np.array([fo.get(x, -1) for x in g])      # only current-season games are ever held out
        A, b0 = R.gram(X, w, y); res = {}
        fg = [(R.gram(X[fold == f], w[fold == f], y[fold == f]), X[fold == f], y[fold == f]) for f in range(5)]
        for lam in RAPM_LAMBDAS:
            sse = n = 0
            for (Af, bf), Xte, yte in fg:
                r = yte - Xte @ R.solve(A - Af, b0 - bf, lam, pen, pv); sse += float(r @ r); n += len(yte)
            res[lam] = round(sse / n, 2)
        out[name] = res; print(name, res, "best", min(res, key=res.get), min(res.values()), flush=True)
    import json; json.dump(out, open(os.path.join(OUT, "rapm_chain_vs_single_2023_24.json"), "w"), indent=1)
