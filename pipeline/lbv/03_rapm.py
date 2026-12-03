"""Step 3. Multi-season RAPM chain (Will's spec), lambda by cross-validation, posterior covariance.

Model, fitted once per target season s on regular-season, non-garbage possessions of seasons s, s-1, s-2:
    100 * points = intercept[season] + home * (+1 offense at home / -1 away) + sum(off coef of 5 offensive players)
                   + sum(def coef of 5 defenders) + noise
  * row weights: 1.0 (season s), 0.5 (s-1), 0.25 (s-2)                                  [time decay]
  * ridge penalty lambda on player coefficients only, pulling each toward his estimate from the fit for season s-1
    (0 = league average if he has none)                                                   [prior chain]
  * o = offensive coefficient; d = MINUS the defensive coefficient, so positive is good on both ends; net = o + d.
Lambda: for each lambda on the grid the whole chain is run, and for every season 5-fold CV by game measures squared
error on held-out CURRENT-season possessions. One lambda (lowest total CV error over all seasons) is used everywhere,
so ratings are on the same scale in every season. Per-season curves are logged in out/lambda_cv.csv.
Uncertainty: posterior covariance sigma^2 * (X'WX + lambda*P)^-1 (sigma^2 = weighted residual variance; prior mean treated
as fixed). `--boot N` additionally runs N game-bootstrap refits for 2023-24 to check the posterior sd.

Writes tmp/rapm.pkl = {season: {"players", "o", "d", "cov" (2k x 2k, coefficient scale), "home", "intercepts", ...}}
"""
import sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, scipy.linalg as sla
from common import *


def window_rows(seasons_idx):
    """Non-garbage possessions of the window seasons, with decay weight and season index."""
    out = []
    for age, s in seasons_idx:
        p = load(f"poss_{s}.pkl")["poss"]; c = load(f"ctx_{s}.pkl")
        keep = ~c.garbage.values & p[OFF + DEF].notna().all(axis=1).values   # (one 2OT period in 2019-20 has no lineups: 22 possessions dropped)
        d = pd.DataFrame({c_: p[c_].astype(str).values[keep] for c_ in OFF + DEF})
        d["game_id"] = p.game_id.astype(str).values[keep]; d["home"] = np.where(p.off_home.values[keep], 1.0, -1.0)
        d["y"] = 100.0 * p.off_pts.values[keep]; d["w"] = RAPM_DECAY[age]; d["age"] = age
        out.append(d)
    return pd.concat(out, ignore_index=True)


def design(rows, players, n_seasons):
    """Sparse [off players | def players | home | one intercept per window season]."""
    k = len(players); n = len(rows); pos = {p: i for i, p in enumerate(players)}
    oi = rows[OFF].apply(lambda col: col.map(pos)).values; di = rows[DEF].apply(lambda col: col.map(pos)).values + k
    r = np.arange(n)
    rr = np.concatenate([np.repeat(r, 5), np.repeat(r, 5), r, r])
    cc = np.concatenate([oi.ravel(), di.ravel(), np.full(n, 2 * k), 2 * k + 1 + rows.age.values])
    dd = np.concatenate([np.ones(10 * n), rows.home.values, np.ones(n)])
    return sp.csr_matrix((dd, (rr, cc)), shape=(n, 2 * k + 1 + n_seasons))


def gram(X, w, y):
    Xw = X.multiply(w[:, None]).tocsr()
    return (X.T @ Xw).toarray(), np.asarray(Xw.T @ y).ravel()


def solve(A, b0, lam, pen, prior):
    """Ridge toward `prior`: (A + lam P) beta = b0 + lam P prior  (equivalent to solving for beta - prior)."""
    M = A + lam * np.diag(pen)
    return sla.solve(M, b0 + lam * pen * prior, assume_a="pos")


def prior_vec(players, prev, ncol):
    v = np.zeros(ncol); k = len(players)
    if prev is not None:
        po = dict(zip(prev["players"], prev["o"])); pdd = dict(zip(prev["players"], prev["d"]))
        v[:k] = [po.get(p, 0.0) for p in players]; v[k:2 * k] = [-pdd.get(p, 0.0) for p in players]
    return v


def main():
    nboot = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 0
    lams = RAPM_LAMBDAS
    prev = {lam: None for lam in lams}; cv_rows = []; cache = {}
    t0 = time.time()
    for si, s in enumerate(SEASONS):
        win = [(age, SEASONS[si - age]) for age in (0, 1, 2) if si - age >= 0]
        rows = window_rows(win); players = sorted(set(rows[OFF + DEF].values.ravel())); k = len(players)
        X = design(rows, players, len(win)); ncol = X.shape[1]; w = rows.w.values; y = rows.y.values
        pen = np.r_[np.ones(2 * k), np.zeros(ncol - 2 * k)]
        games = rows.game_id.unique(); rng = np.random.default_rng(si)
        fold_of = dict(zip(rng.permutation(games), np.arange(len(games)) % RAPM_CV_FOLDS)); fold = rows.game_id.map(fold_of).values
        A, b0 = gram(X, w, y); cur = rows.age.values == 0
        folds = []
        for f in range(RAPM_CV_FOLDS):
            te = fold == f; Af, bf = gram(X[te], w[te], y[te]); folds.append((Af, bf, X[te & cur], y[te & cur]))
        for lam in lams:
            pv = prior_vec(players, prev[lam], ncol); sse = 0.0; n = 0
            for Af, bf, Xte, yte in folds:
                beta = solve(A - Af, b0 - bf, lam, pen, pv); r = yte - Xte @ beta; sse += float(r @ r); n += len(yte)
            cv_rows.append({"season": s, "lambda": lam, "cv_mse": sse / n, "n_test": n})
            beta = solve(A, b0, lam, pen, pv)
            prev[lam] = {"players": players, "o": beta[:k], "d": -beta[k:2 * k]}
        cache[s] = None
        print(s, "players", k, "rows", len(rows), "cv", [round(r["cv_mse"], 1) for r in cv_rows[-len(lams):]], round(time.time() - t0), "s", flush=True)
    cv = pd.DataFrame(cv_rows)
    tot = cv.assign(sse=cv.cv_mse * cv.n_test).groupby("lambda").agg(sse=("sse", "sum"), n=("n_test", "sum")); tot["cv_mse"] = tot.sse / tot.n
    best = int(tot.cv_mse.idxmin())
    cv["season_best"] = cv.groupby("season").cv_mse.transform("min") == cv.cv_mse
    allrow = tot.reset_index().assign(season="ALL (pooled)", n_test=tot.n.values, season_best=lambda d: d["lambda"] == best)[["season", "lambda", "cv_mse", "n_test", "season_best"]]
    cv = pd.concat([cv, allrow], ignore_index=True); cv["chosen"] = cv["lambda"] == best
    cv.round(3).to_csv(os.path.join(OUT, "lambda_cv.csv"), index=False)
    print("chosen lambda", best, tot.cv_mse.round(2).to_dict(), flush=True)

    # ---- final chain at the chosen lambda, with posterior covariance
    res = {}; prev1 = None
    for si, s in enumerate(SEASONS):
        win = [(age, SEASONS[si - age]) for age in (0, 1, 2) if si - age >= 0]
        rows = window_rows(win); players = sorted(set(rows[OFF + DEF].values.ravel())); k = len(players)
        X = design(rows, players, len(win)); ncol = X.shape[1]; w = rows.w.values; y = rows.y.values
        pen = np.r_[np.ones(2 * k), np.zeros(ncol - 2 * k)]
        A, b0 = gram(X, w, y); pv = prior_vec(players, prev1, ncol)
        M = A + best * np.diag(pen); Minv = sla.inv(M); beta = Minv @ (b0 + best * pen * pv)
        resid = y - X @ beta; sigma2 = float((w * resid ** 2).sum() / w.sum())
        cov = (sigma2 * Minv[:2 * k, :2 * k]).astype(np.float32)
        cur = rows[rows.age == 0]
        res[s] = {"players": players, "o": beta[:k], "d": -beta[k:2 * k], "cov": cov, "home": float(beta[2 * k]),
                  "intercepts": {SEASONS[si - a]: float(beta[2 * k + 1 + a]) for a, _ in win}, "sigma2": sigma2,
                  "lambda": best, "n_rows": int(len(rows)), "n_rows_current": int(len(cur)),
                  "in_current": np.isin(players, np.unique(cur[OFF + DEF].values.ravel())),
                  "had_prior": np.array([prev1 is not None and p in set(prev1["players"]) for p in players])}
        prev1 = res[s]
        o, d = res[s]["o"], res[s]["d"]; ic = res[s]["in_current"]
        print(s, f"home {res[s]['home']:.2f} icpt {beta[2*k+1]:.1f} sigma {sigma2**.5:.1f} sd(o) {o[ic].std():.2f} sd(d) {d[ic].std():.2f} "
              f"median post sd o {np.sqrt(np.diag(cov)[:k][ic]).mean():.2f}", flush=True)
        if nboot and s == "2023-24":
            gl = rows.game_id.values; ug, gi = np.unique(gl, return_inverse=True); rng = np.random.default_rng(1); draws = []
            for b in range(nboot):
                mult = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[gi]
                Ab, bb = gram(X, w * mult, y); draws.append(solve(Ab, bb, best, pen, pv)[:2 * k])
            D = np.array(draws); res[s]["boot_sd_o"] = D[:, :k].std(0); res[s]["boot_sd_d"] = D[:, k:].std(0)
            res[s]["boot_sd_net"] = (D[:, :k] - D[:, k:]).std(0)
            psd = np.sqrt(np.diag(cov)[:k])
            print("bootstrap check 2023-24: mean boot sd o", D[:, :k].std(0)[ic].mean().round(3), "mean posterior sd o", psd[ic].mean().round(3), flush=True)
    save(res, "rapm.pkl")


if __name__ == "__main__":
    main()
