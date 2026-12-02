"""Phase 3a: our own win-probability (WP) model and possession leverage. No external WP models (CLAUDE.md).

**Model.** Logistic regression, one row per possession, seen from the team with the ball. Target: did that team win
the game? With ``m`` = score margin (offense minus defense) at the start of the possession, ``t`` = minutes left in
the game (in overtime: minutes left in that overtime), ``h`` = +1 if the offense is at home, -1 if away:

====================  =====================  ====================================================================
feature               formula                why
====================  =====================  ====================================================================
margin                m                      a lead is worth more the bigger it is
margin x time         m / sqrt(t + 0.25)     ... and the less time is left (a 5-point lead with 1:00 left is nearly
                                             safe, with 40:00 left it isn't). Score changes over time behave like
                                             a random walk, so the lead's weight grows with 1/sqrt(time left).
home x time           h * sqrt(t / 48)       home-court advantage applies to the minutes still to play
possession            1 / sqrt(t + 0.25)     having the ball is worth about one point, which matters more late
seconds remaining     t / 48                 lets the baseline move over the game
====================  =====================  ====================================================================

Trained on regular-season games of the working seasons (minus the 2019-20 bubble and 2020-21, SPEC 6.6) and applied
to every possession. 20% of games are held out to report the Brier score and a calibration plot before the final fit
on all training games.

**Leverage** of a possession (SPEC 3, Phase 3) = the expected absolute change in the offense's WP over the possession:
sum over k = 0..4 points of P(k) * |WP after scoring k - WP now|, where P(k) is the league's distribution of points per
possession and "after" means the other team has the ball about one average possession later. Leverage is then
scaled so the season's average possession = 1. Garbage time comes out near 0, a tied game in the last minute far above 1.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from src import config

FEATURES = ["margin", "margin_x_time", "home_x_time", "possession", "seconds_remaining"]


def design(margin, sec_left, home_sign) -> np.ndarray:
    """Feature matrix for the WP model (see module docstring). Inputs are arrays from the offense's point of view."""
    m = np.asarray(margin, dtype=float)
    t = np.clip(np.asarray(sec_left, dtype=float), 0, None) / 60
    h = np.asarray(home_sign, dtype=float)
    inv = 1 / np.sqrt(t + config.WP_TIME_OFFSET_MIN)
    return np.column_stack([m, m * inv, h * np.sqrt(t / 48), inv, t / 48])


class WPModel:
    """A fitted WP model: coefficients plus the inputs leverage needs (points-per-possession distribution, average
    possession length). Saved to / loaded from JSON so every season uses exactly the same model."""

    def __init__(self, coef, intercept, pts_dist, poss_seconds, meta=None):
        self.coef = np.asarray(coef, dtype=float)
        self.intercept = float(intercept)
        self.pts_dist = {int(k): float(v) for k, v in pts_dist.items()}
        self.poss_seconds = float(poss_seconds)
        self.meta = meta or {}

    # ------------------------------------------------------------------ prediction
    def wp(self, margin, sec_left, home_sign) -> np.ndarray:
        """P(the team with the ball wins) for arrays of game states."""
        z = design(margin, sec_left, home_sign) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))

    def wp_after(self, margin_after, sec_left_after, home_sign) -> np.ndarray:
        """The same team's WP after its possession, when the opponent has the ball. At the end of regulation or
        overtime (no time left) the result is decided: 1 if ahead, 0 if behind, 0.5 if tied (overtime)."""
        live = 1 - self.wp(-np.asarray(margin_after), sec_left_after, -np.asarray(home_sign))
        done = np.select([margin_after > 0, margin_after < 0], [1.0, 0.0], default=0.5)
        return np.where(np.asarray(sec_left_after) <= 0, done, live)

    def leverage_raw(self, margin, sec_left, home_sign) -> np.ndarray:
        """Expected |change in WP| over one possession (unscaled)."""
        margin, sec_left, home_sign = (np.asarray(x, dtype=float) for x in (margin, sec_left, home_sign))
        wp0 = self.wp(margin, sec_left, home_sign)
        t1 = sec_left - self.poss_seconds
        return sum(p * np.abs(self.wp_after(margin + k, t1, home_sign) - wp0) for k, p in self.pts_dist.items())

    # ------------------------------------------------------------------ persistence
    def to_json(self) -> dict:
        return {"features": FEATURES, "coef": self.coef.tolist(), "intercept": self.intercept,
                "time_offset_min": config.WP_TIME_OFFSET_MIN, "pts_dist": self.pts_dist,
                "poss_seconds": self.poss_seconds, "meta": self.meta}

    def save(self, path=config.WP_MODEL_FILE) -> None:
        path.write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path=config.WP_MODEL_FILE) -> "WPModel":
        d = json.loads(path.read_text())
        return cls(d["coef"], d["intercept"], d["pts_dist"], d["poss_seconds"], d.get("meta"))


# ---------------------------------------------------------------------------------------------- training
def training_rows(poss: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """Regular-season possessions with the outcome (did the offense win?), minus games excluded by
    ``config.wp_training_excluded``."""
    rs = poss[poss["phase"] == "regular"].copy()
    won = team_games.assign(won=team_games["pts"] > team_games["opp_pts"]).set_index(["game_id", "team"])["won"]
    rs["won"] = won.reindex(pd.MultiIndex.from_arrays([rs["game_id"], rs["offense"]])).values.astype(bool)
    keep = [not config.wp_training_excluded(s, d) for s, d in zip(rs["season"], rs["date"])]
    rs = rs[np.array(keep, dtype=bool)]
    rs["home_sign"] = np.where(rs["off_home"], 1, -1)
    return rs


def _fit(rows: pd.DataFrame) -> LogisticRegression:
    """Unpenalized logistic regression on the WP features."""
    X = design(rows["margin_start"], rows["sec_left_game"], rows["home_sign"])
    return LogisticRegression(penalty=None, max_iter=2000).fit(X, rows["won"])


def _calibration(pred: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted vs. observed win rate in equal-width WP bins."""
    b = np.minimum((pred * bins).astype(int), bins - 1)
    df = pd.DataFrame({"bin": b, "pred": pred, "y": y})
    return df.groupby("bin").agg(n=("y", "size"), predicted=("pred", "mean"), observed=("y", "mean")).reset_index()


def fit_wp_model(rows: pd.DataFrame, seed: int = 0) -> tuple[WPModel, dict]:
    """Hold out ``WP_TEST_SHARE`` of games to measure the model, then refit on all training games.

    Returns the final model and a report dict (Brier scores, baselines, calibration table) for docs/methodology.md.
    """
    split = GroupShuffleSplit(n_splits=1, test_size=config.WP_TEST_SHARE, random_state=seed)
    tr_idx, te_idx = next(split.split(rows, groups=rows["game_id"]))
    train, test = rows.iloc[tr_idx], rows.iloc[te_idx]
    m = _fit(train)
    p = m.predict_proba(design(test["margin_start"], test["sec_left_game"], test["home_sign"]))[:, 1]
    y = test["won"].to_numpy(dtype=float)
    base = LogisticRegression(penalty=None).fit(train[["margin_start"]], train["won"])
    p_base = base.predict_proba(test[["margin_start"]])[:, 1]
    late = (test["sec_left_game"] <= 300).to_numpy() & (test["period"] >= 4).to_numpy()
    brier = lambda pp, yy: float(np.mean((pp - yy) ** 2))
    cal = _calibration(p, y)
    big = cal[cal["n"] >= 500]
    report = {
        "train_games": int(train["game_id"].nunique()), "test_games": int(test["game_id"].nunique()),
        "test_possessions": int(len(test)),
        "brier_test": brier(p, y), "brier_margin_only": brier(p_base, y), "brier_coin_flip": 0.25,
        "brier_test_last5": brier(p[late], y[late]), "brier_margin_only_last5": brier(p_base[late], y[late]),
        "max_calibration_gap": float((big["observed"] - big["predicted"]).abs().max()),
        "calibration": cal.to_dict("records"),
    }
    final = _fit(rows)
    pts = rows["off_pts"].clip(upper=4).value_counts(normalize=True).sort_index()
    dur = float((rows["end_s"] - rows["start_s"]).mean())
    meta = {"seasons": sorted(rows["season"].unique().tolist()), "games": int(rows["game_id"].nunique()),
            "possessions": int(len(rows)), "report": report}
    return WPModel(final.coef_[0], final.intercept_[0], pts.to_dict(), dur, meta), report


def tag_wp(poss: pd.DataFrame, model: WPModel) -> pd.DataFrame:
    """WP (offense's point of view, at the start of the possession) and leverage, scaled to average 1 over the
    season's regular-season possessions."""
    home_sign = np.where(poss["off_home"], 1, -1)
    out = pd.DataFrame({"poss_id": poss["poss_id"].values})
    out["wp_off"] = model.wp(poss["margin_start"], poss["sec_left_game"], home_sign)
    raw = model.leverage_raw(poss["margin_start"], poss["sec_left_game"], home_sign)
    rs = (poss["phase"] == "regular").to_numpy()
    out["leverage"] = raw / raw[rs].mean()
    return out


def calibration_figure(report: dict, model: WPModel, path) -> None:
    """Two-panel PNG for docs and the deck: (1) predicted vs. observed WP on held-out games, (2) the model's WP by
    margin at several times left, as a sanity check."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cal = pd.DataFrame(report["calibration"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="perfect calibration")
    ax[0].plot(cal["predicted"], cal["observed"], "o-", color="#2f6fdb", label="our model (held-out games)")
    ax[0].set(xlabel="Predicted win probability", ylabel="Observed win rate",
              title=f"Calibration on {report['test_games']} held-out games (Brier {report['brier_test']:.3f})")
    ax[0].legend(loc="upper left", frameon=False)
    m = np.arange(-20, 21)
    for mins, shade in [(36, "#c6d6f3"), (24, "#8fb0e9"), (12, "#5a8be2"), (5, "#2f6fdb"), (1, "#173a78")]:
        ax[1].plot(m, model.wp(m, np.full(len(m), mins * 60), np.ones(len(m))), color=shade, label=f"{mins} min left")
    ax[1].axhline(0.5, color="#999999", lw=1, ls="--")
    ax[1].set(xlabel="Home team's lead (home team has the ball)", ylabel="Home team's win probability",
              title="Model WP by lead and time left")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
