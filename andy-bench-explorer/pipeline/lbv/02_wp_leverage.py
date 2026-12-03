"""Step 2. Win-probability model, leverage and situation flags for every possession.

Reads tmp/poss_<season>.pkl; writes tmp/ctx_<season>.pkl (one row per possession, same order) and out/wp_model.json.

WP model (Will's src/wp_model.py): logistic regression, one row per possession from the offense's point of view,
target = offense wins the game. Features: margin; margin/sqrt(t+0.25) [margin x time]; h*sqrt(t/48) [home];
1/sqrt(t+0.25) [possession]; t/48 [seconds remaining]; t = minutes left (in OT: left in that OT), h = +1 home / -1 away.
Training set: all regular-season games 2014-15..2025-26 except 2019-20 games from July 2020 on and all of 2020-21.
20% of training games are held out for the Brier score / calibration table; the final model is refit on all of them.

Leverage = sum_k P(k) * |WP_after(k) - WP_before|, k = 0..4 points (league frequencies), "after" = the other team has
the ball one average possession later; if the clock runs out the game is decided (win 1 / loss 0 / tie 0.5 = overtime).
Scaled so each season's average regular-season possession = 1.
"""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from common import *


def wp(coef, icpt, m, t, h):
    return 1 / (1 + np.exp(-(wp_design(m, t, h) @ coef + icpt)))


def leverage_raw(coef, icpt, pts_dist, poss_sec, m, t, h):
    m, t, h = (np.asarray(x, float) for x in (m, t, h))
    wp0 = wp(coef, icpt, m, t, h); t1 = t - poss_sec; out = 0
    for k, pk in pts_dist.items():
        live = 1 - wp(coef, icpt, -(m + k), t1, -h)
        done = np.select([m + k > 0, m + k < 0], [1.0, 0.0], 0.5)
        out = out + pk * np.abs(np.where(t1 <= 0, done, live) - wp0)
    return out


def main():
    rows = []
    for s in SEASONS:
        d = load(f"poss_{s}.pkl"); p, g = d["poss"], d["games"]
        hw = (g.hs > g.as_)
        gid = p.game_id.astype(str)
        won = np.where(p.off_home, hw.reindex(gid).values, ~hw.reindex(gid).values)
        rows.append(pd.DataFrame({"season": s, "game_id": gid.values, "date": p.date.astype(str).values, "period": p.period.values,
                                  "m": p.margin_start.values, "t": p.sec_left.values, "h": np.where(p.off_home, 1, -1), "won": won.astype(int),
                                  "pts": p.off_pts.values, "dur": (p.end_s - p.start_s).values}))
    R = pd.concat(rows, ignore_index=True)
    excl = np.array([wp_training_excluded(s, d) for s, d in zip(R.season, R.date)])
    T = R[~excl]
    fit = lambda df: LogisticRegression(penalty=None, max_iter=3000).fit(wp_design(df.m, df.t, df.h), df.won)
    # held-out evaluation: 20% of training games
    games = T.game_id.unique(); rng = np.random.default_rng(0); test_g = set(rng.choice(games, int(len(games) * WP_TEST_SHARE), replace=False))
    is_te = T.game_id.isin(test_g).values; tr, te = T[~is_te], T[is_te]
    m0 = fit(tr); pte = m0.predict_proba(wp_design(te.m, te.t, te.h))[:, 1]; y = te.won.values
    base = LogisticRegression(penalty=None).fit(tr[["m"]], tr.won); pb = base.predict_proba(te[["m"]])[:, 1]
    late = ((te.period >= 4) & (te.t <= 300)).values
    b = np.minimum((pte * 10).astype(int), 9)
    cal = pd.DataFrame({"bin": b, "p": pte, "y": y}).groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index()
    brier = lambda a, c: float(np.mean((a - c) ** 2))
    final = fit(T); coef, icpt = final.coef_[0], float(final.intercept_[0])
    pts_dist = T.pts.clip(upper=4).value_counts(normalize=True).sort_index().to_dict(); poss_sec = float(T.dur.mean())
    # Brier of the final model applied to the excluded (bubble / 2020-21) games, as an out-of-sample check
    E = R[excl]; pe = wp(coef, icpt, E.m, E.t, E.h)
    report = {"features": ["margin", "margin_x_time", "home_x_time", "possession", "seconds_remaining"],
              "feature_formulas": ["m", "m/sqrt(t+0.25)", "h*sqrt(t/48)", "1/sqrt(t+0.25)", "t/48"],
              "coef": coef.tolist(), "intercept": icpt, "pts_dist": {int(k): float(v) for k, v in pts_dist.items()}, "poss_seconds": poss_sec,
              "training": {"seasons": sorted(T.season.unique()), "excluded": "2019-20 games from 2020-07 on; all of 2020-21",
                           "games": int(T.game_id.nunique()), "possessions": int(len(T))},
              "holdout": {"train_games": int(tr.game_id.nunique()), "test_games": int(te.game_id.nunique()), "test_possessions": int(len(te)),
                          "coef_train80": m0.coef_[0].tolist(), "intercept_train80": float(m0.intercept_[0]),
                          "brier_test": brier(pte, y), "brier_margin_only": brier(pb, y), "brier_coin_flip": 0.25,
                          "brier_test_last5": brier(pte[late], y[late]), "brier_margin_only_last5": brier(pb[late], y[late]),
                          "max_calibration_gap": float((cal.predicted - cal.observed).abs().max()),
                          "calibration": cal.round(4).to_dict("records")},
              "excluded_games_check": {"games": int(E.game_id.nunique()), "brier": brier(pe, E.won.values)}}
    R["wp"] = wp(coef, icpt, R.m, R.t, R.h)
    R["lev_raw"] = leverage_raw(coef, icpt, pts_dist, poss_sec, R.m, R.t, R.h)
    per_season = {}
    for s in SEASONS:
        x = R[R.season == s]
        lev = x.lev_raw / x.lev_raw.mean()
        late = x.period >= 4
        garbage = late & ((x.wp < GARBAGE_WP) | (x.wp > 1 - GARBAGE_WP))
        clutch = late & (x.t <= CLUTCH_SECONDS) & (x.m.abs() <= CLUTCH_MARGIN)
        thr = float(lev.quantile(HIGH_LEVERAGE_Q)); high = lev >= thr
        ctx = pd.DataFrame({"wp": x.wp.values.astype(np.float32), "lev": lev.values.astype(np.float32), "garbage": garbage.values,
                            "clutch": clutch.values, "high": high.values})
        save(ctx, f"ctx_{s}.pkl")
        per_season[s] = {"lev_mean": float(lev.mean()), "lev_garbage_mean": float(lev[garbage].mean()), "garbage_share": float(garbage.mean()),
                         "lev_clutch_mean": float(lev[clutch].mean()), "clutch_share": float(clutch.mean()), "high_lev_threshold": thr,
                         "high_share": float(high.mean()), "lev_max": float(lev.max()),
                         "brier_all_poss": brier(x.wp.values, x.won.values)}
        print(s, {k: round(v, 3) for k, v in per_season[s].items()}, flush=True)
    report["per_season"] = per_season
    json.dump(report, open(os.path.join(OUT, "wp_model.json"), "w"), indent=1)
    print(json.dumps({k: report[k] for k in ["coef", "intercept", "pts_dist", "poss_seconds"]}, indent=1)); print(json.dumps(report["holdout"], indent=1))


if __name__ == "__main__":
    main()
