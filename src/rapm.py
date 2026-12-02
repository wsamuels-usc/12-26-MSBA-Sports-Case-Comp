"""Phase 4a: RAPM (regularized adjusted plus-minus), offense and defense, per 100 possessions (SPEC 3 Phase 4, 6.3).

**Model.** One row per regular-season possession. Target ``y`` = 100 x points the offense scored. Columns: +1 for each of
the five offensive players (their *offensive* coefficient), +1 for each of the five defenders (their *defensive*
coefficient), a home-court column (+1 offense at home, -1 away) and an unpenalized intercept (league points per 100).
A player's coefficient is the change in points per 100 possessions when he replaces an average player, holding the
other nine fixed, which adjusts for teammates and opponents.

Ridge penalty ``lambda`` pulls every player toward a prior (0 = league average, or his previous-season estimate when one
exists, SPEC 6.6). Solved exactly from the normal equations: (X'WX + lambda P) b = X'W(y - X prior), where W holds
row weights (season decay, bootstrap resampling) and P penalizes player columns only.

* Offense RAPM ``o`` = his offensive coefficient. Defense RAPM ``d`` = minus his defensive coefficient, so positive is
  good on both ends. Net = o + d.
* ``lambda`` is chosen by 5-fold cross-validation split by game, from ``config.RAPM_LAMBDAS`` (context fits:
  ``RAPM_CONTEXT_LAMBDAS``), and logged.
* Garbage time is left out (the dashboard's default view excludes it too).
* Uncertainty: refit on ``RAPM_BOOTSTRAP`` resamples of games (same lambda); the spread gives ranges for RAPM and LBV.

**Contexts** (SPEC 6.3), each shrunk toward the player's overall estimate (the overall fit is the prior):
``overall``; ``high_lev`` (top 20% leverage possessions); ``vs_starters`` (his offense on possessions where the
defense had 3+ of its starters on, his defense where the offense had 3+); ``vs_bench`` (same, 0 starters).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import config

OFF = [f"off_{i}" for i in range(1, 6)]
DEF = [f"def_{i}" for i in range(1, 6)]

#: Context name -> (row filter for offensive coefficients, row filter for defensive coefficients, label).
CONTEXTS = {
    "overall": (lambda p: p["ok"], lambda p: p["ok"], "Overall"),
    "high_lev": (lambda p: p["ok"] & p["high_lev"], lambda p: p["ok"] & p["high_lev"], "High leverage"),
    "vs_starters": (lambda p: p["ok"] & (p["def_starters"] >= 3), lambda p: p["ok"] & (p["off_starters"] >= 3),
                    "vs. majority-starter lineups"),
    "vs_bench": (lambda p: p["ok"] & (p["def_starters"] == 0), lambda p: p["ok"] & (p["off_starters"] == 0),
                 "vs. all-bench lineups"),
}


def rapm_rows(poss: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    """Regular-season possessions joined to their context, with ``ok`` = not garbage time."""
    p = poss[poss["phase"] == "regular"].merge(ctx[["poss_id", "garbage", "high_lev", "leverage"]], on="poss_id")
    p["ok"] = ~p["garbage"]
    return p.reset_index(drop=True)


class Design:
    """Sparse design matrix for a set of possessions: [offense players | defense players | home | intercept]."""

    def __init__(self, rows: pd.DataFrame, players: list[str]):
        self.players = players
        n, k = len(rows), len(players)
        pos = {p: i for i, p in enumerate(players)}
        oi = np.vectorize(pos.get)(rows[OFF].to_numpy())
        di = np.vectorize(pos.get)(rows[DEF].to_numpy()) + k
        r = np.repeat(np.arange(n), 5)
        home = np.where(rows["off_home"].to_numpy(), 1.0, -1.0)
        data = np.concatenate([np.ones(10 * n), home, np.ones(n)])
        rr = np.concatenate([r, r, np.arange(n), np.arange(n)])
        cc = np.concatenate([oi.ravel(), di.ravel(), np.full(n, 2 * k), np.full(n, 2 * k + 1)])
        self.X = sp.csr_matrix((data, (rr, cc)), shape=(n, 2 * k + 2))
        self.y = 100.0 * rows["off_pts"].to_numpy(dtype=float)
        self.games = rows["game_id"].to_numpy()
        self.n_players = k

    def penalty(self) -> np.ndarray:
        """Diagonal of P: 1 for player columns, 0 for home and intercept (left unpenalized)."""
        return np.r_[np.ones(2 * self.n_players), 0.0, 0.0]

    def gram(self, w: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """X'WX (dense) and X'W(y - X prior) for row weights ``w``."""
        Xw = self.X.multiply(w[:, None]).tocsr()
        A = (self.X.T @ Xw).toarray()
        b = Xw.T @ (self.y - self.X @ prior)
        return A, np.asarray(b).ravel()


def _solve(A: np.ndarray, b: np.ndarray, lam: float, pen: np.ndarray, prior: np.ndarray) -> np.ndarray:
    return np.linalg.solve(A + lam * np.diag(pen), b) + prior


def _prior_vector(players: list[str], prior: pd.DataFrame | None) -> np.ndarray:
    """Stack a prior (columns ``o``, ``d`` indexed by player) into coefficient order; 0 where missing."""
    k = len(players)
    v = np.zeros(2 * k + 2)
    if prior is not None:
        pr = prior.reindex(players)
        v[:k] = pr["o"].fillna(0).to_numpy()
        v[k:2 * k] = -pr["d"].fillna(0).to_numpy()  # defensive coefficient = minus defense RAPM
    return v


def cross_validate(des: Design, w: np.ndarray, prior: np.ndarray, lambdas=None, folds=None, seed: int = 0) -> dict:
    """Pick lambda by K-fold cross-validation over games (weighted squared error on held-out possessions)."""
    lambdas = list(lambdas or config.RAPM_LAMBDAS)
    folds = folds or config.RAPM_CV_FOLDS
    games = np.unique(des.games)
    rng = np.random.default_rng(seed)
    fold_of_game = dict(zip(rng.permutation(games), np.arange(len(games)) % folds))
    fold = np.vectorize(fold_of_game.get)(des.games)
    A_all, b_all = des.gram(w, prior)
    pen = des.penalty()
    err = np.zeros((folds, len(lambdas)))
    wsum = np.zeros(folds)
    for f in range(folds):
        test = fold == f
        wt = np.where(test, w, 0.0)
        A_t, b_t = des.gram(wt, prior)
        A_tr, b_tr = A_all - A_t, b_all - b_t
        Xte = des.X[test]
        for j, lam in enumerate(lambdas):
            beta = _solve(A_tr, b_tr, lam, pen, prior)
            resid = des.y[test] - Xte @ beta
            err[f, j] = np.sum(w[test] * resid ** 2)
        wsum[f] = w[test].sum()
    mse = err.sum(axis=0) / wsum.sum()
    best = int(np.argmin(mse))
    return {"lambdas": lambdas, "cv_mse": mse.round(2).tolist(), "lambda": lambdas[best],
            "at_grid_edge": best in (0, len(lambdas) - 1)}


def fit(des: Design, w: np.ndarray, lam: float, prior: np.ndarray) -> np.ndarray:
    """Coefficients for one lambda."""
    A, b = des.gram(w, prior)
    return _solve(A, b, lam, des.penalty(), prior)


def _to_frame(beta: np.ndarray, players: list[str]) -> pd.DataFrame:
    k = len(players)
    o, d = beta[:k], -beta[k:2 * k]
    return pd.DataFrame({"player_id": players, "o": o, "d": d, "net": o + d})


def fit_season(rows: pd.DataFrame, prior: pd.DataFrame | None = None, weights: np.ndarray | None = None,
               bootstrap: int = 0, seed: int = 0) -> tuple[pd.DataFrame, dict, pd.DataFrame | None]:
    """Fit every context for one season.

    ``rows``: possessions from :func:`rapm_rows` (may include earlier seasons, down-weighted by ``weights``).
    ``prior``: previous-season overall estimates (``o``, ``d`` by player) or None for league average.
    Returns (estimates: one row per player x context, log dict, bootstrap draws of the overall fit or None).
    """
    w_base = np.ones(len(rows)) if weights is None else np.asarray(weights, dtype=float)
    players = sorted(set(rows[OFF + DEF].to_numpy().ravel()))
    des = Design(rows, players)
    log: dict = {"players": len(players)}
    out = []
    overall = None
    for name, (off_rows, def_rows, label) in CONTEXTS.items():
        prior_df = prior if name == "overall" else overall.set_index("player_id")[["o", "d"]]
        pv = _prior_vector(players, prior_df)
        fits = {}
        for side, rule in [("o", off_rows), ("d", def_rows)]:
            mask = rule(rows).to_numpy()
            if side == "d" and name in ("overall", "high_lev"):
                fits["d"] = fits["o"]  # same rows: one joint fit gives both
                continue
            w = np.where(mask, w_base, 0.0)
            grid = config.RAPM_LAMBDAS if name == "overall" else config.RAPM_CONTEXT_LAMBDAS
            cv = cross_validate(des, w, pv, lambdas=grid, seed=seed)
            beta = fit(des, w, cv["lambda"], pv)
            fits[side] = (beta, cv, mask)
            log[f"{name}_{side}" if name in ("vs_starters", "vs_bench") else name] = {
                **cv, "possessions": int(mask.sum()), "intercept": round(float(beta[-1]), 2),
                "home_per_100": round(float(beta[-2]), 2)}
        est = _to_frame(fits["o"][0], players)
        est["d"] = _to_frame(fits["d"][0], players)["d"]
        est["net"] = est["o"] + est["d"]
        # Possessions behind each number: his offensive / defensive possessions in the rows used.
        for side, cols in [("o", OFF), ("d", DEF)]:
            m = fits[side][2]
            cnt = pd.Series(rows.loc[m, cols].to_numpy().ravel()).value_counts()
            est[f"poss_{side}"] = cnt.reindex(players).fillna(0).astype(int).to_numpy()
        est["context"] = name
        out.append(est)
        if name == "overall":
            overall = est
            log["prior"] = "previous season" if prior is not None else "league average (no previous season)"

    draws = None
    if bootstrap:
        lam = log["overall"]["lambda"]
        mask = CONTEXTS["overall"][0](rows).to_numpy()
        pv = _prior_vector(players, prior)
        rng = np.random.default_rng(seed)
        games = np.unique(des.games)
        gidx = pd.Index(games).get_indexer(des.games)
        res = []
        for b in range(bootstrap):
            mult = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games))
            w = np.where(mask, w_base * mult[gidx], 0.0)
            res.append(_to_frame(fit(des, w, lam, pv), players).assign(b=b))
        draws = pd.concat(res, ignore_index=True)[["b", "player_id", "o", "d"]]
        draws[["o", "d"]] = draws[["o", "d"]].astype(np.float32)
    return pd.concat(out, ignore_index=True), log, draws
