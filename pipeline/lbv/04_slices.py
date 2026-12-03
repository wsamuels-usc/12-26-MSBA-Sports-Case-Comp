"""Step 4. Roles, opponent-defense tiers, LBV inputs and additive situational residual sums, one season at a time.

Reads tmp/poss_*.pkl, tmp/ctx_*.pkl, tmp/rapm.pkl. Writes tmp/slices_<season>.pkl with:
  roles      player-team: gp, gs, bench_games, bench_pct, minutes, mpg, bench_eligible, judged_on, team minutes rank
  lbvin      player-team-role: poss_off/def and leverage-weighted poss (ALL possessions; garbage time carries ~0 leverage)
  sit        player-team-role-parity-side-situation-tier: n, s1 (sum of base residual), s2 (sum of squares), lev
  cell       player-team-role-parity-side-time bucket-score bucket: same sums
  own        player: the rating of his that the expectation used (previous-season RAPM, else same-season) -> added back
  teamdef    team: points allowed per 100 possessions, rank, tier

Per-possession residual (SITUATIONAL_LBV section 2.1). With R = previous-season RAPM (same-season fallback) for all ten:
    base = (points - lg_ppp) - (sum O_R of the 5 on offense - sum D_R of the 5 defenders + home_term) / 100
  offensive residual of player i = base + O_R(i)/100   (the other nine's expectation; his own rating is taken back out)
  defensive residual of player j = -base + D_R(j)/100  (positive = better defense than expected)
so slice sums only need n, sum(base), sum(base^2); the player's own R is added when the score is formed.
lg_ppp is centered per season and side so that the league's possession-weighted mean residual equals the league's
possession-weighted mean RAPM (the uncentered means are reported in the checks).
"""
import sys
import numpy as np, pandas as pd
from common import *

SITS = ["all", "home", "away", "b2b", "trail10_q13", "lead10_q13", "clutch", "clutch_trail", "clutch_lead_tied", "high_lev"]
TIERS = ["top", "mid", "bottom"]
TIME_B = ["Q1-Q3", "Q4 before last 6:00", "Q4 last 6:00 + OT"]
SCORE_B = ["down 11+", "down 6-10", "down 1-5", "tied", "up 1-5", "up 6-10", "up 11+"]


def build(si, rapm):
    s = SEASONS[si]; d = load(f"poss_{s}.pkl"); p, pg, games = d["poss"], d["pg"], d["games"]; ctx = load(f"ctx_{s}.pkl")
    ok = p[OFF + DEF].notna().all(axis=1).values
    p = p[ok].reset_index(drop=True); ctx = ctx[ok].reset_index(drop=True)
    pg = pg[pg.player.notna()]
    # ---------------- roles
    g = pg[pg.sec > 0].assign(bench=lambda x: ~x.started)
    roles = g.groupby(["player", "team"]).agg(gp=("game_id", "nunique"), gs=("started", "sum"), bench_games=("bench", "sum"), minutes=("sec", "sum")).reset_index()
    roles["minutes"] /= 60; roles["bench_pct"] = roles.bench_games / roles.gp; roles["mpg"] = roles.minutes / roles.gp
    enough = (roles.gp >= MIN_GP) & (roles.mpg >= MIN_MPG)
    roles["bench_eligible"] = (enough & (roles.bench_pct >= BENCH_PCT_MIN)).astype(int)
    roles["judged_on"] = np.where(roles.bench_eligible == 1, "bench", "all")
    roles["min_rank"] = roles.groupby("team").minutes.rank(ascending=False, method="first").astype(int)
    # ---------------- team defense tiers (same season), back-to-backs, game parity
    off = p.offense.astype(str).values; dfn = p.defense.astype(str).values
    td = pd.DataFrame({"team": dfn, "pts": p.off_pts.values}).groupby("team").pts.agg(["sum", "size"])
    td["drtg"] = 100 * td["sum"] / td["size"]; td["rank"] = td.drtg.rank(method="first").astype(int)
    td["tier"] = np.select([td["rank"] <= 10, td["rank"] <= 20], ["top", "mid"], "bottom")
    tier_code = td.tier.map({t: i for i, t in enumerate(TIERS)})
    tg = pd.concat([games[["date", "ht"]].set_axis(["date", "team"], axis=1), games[["date", "at"]].set_axis(["date", "team"], axis=1)]).reset_index()
    tg["date"] = pd.to_datetime(tg.date); tg = tg.sort_values(["team", "date"])
    tg["b2b"] = (tg.date - tg.groupby("team").date.shift()).dt.days == 1
    tg["parity"] = tg.groupby("team").cumcount() % 2
    b2b = {(a, b): c for a, b, c in zip(tg.game_id, tg.team, tg.b2b)}; par = {(a, b): c for a, b, c in zip(tg.game_id, tg.team, tg.parity)}
    # ---------------- expectation from the other nine (R = previous-season estimate, else same-season)
    cur = rapm[s]; prv = rapm[SEASONS[si - 1]] if si > 0 else None
    Ro = dict(zip(cur["players"], cur["o"])); Rd = dict(zip(cur["players"], cur["d"])); src = {pl: "same" for pl in cur["players"]}
    if prv is not None:
        for pl, o_, d_ in zip(prv["players"], prv["o"], prv["d"]):
            Ro[pl] = o_; Rd[pl] = d_; src[pl] = "prev"
    Pn = {c: p[c].astype(str).values for c in OFF + DEF}
    So = sum(pd.Series(Pn[c]).map(Ro).values for c in OFF); Sd = sum(pd.Series(Pn[c]).map(Rd).values for c in DEF)
    hs = np.where(p.off_home.values, 1.0, -1.0); pts = p.off_pts.values.astype(float)
    garb = ctx.garbage.values; lev = ctx.lev.values.astype(float)
    lg = pts[~garb].mean()
    base0 = (pts - lg) - (So - Sd + cur["home"] * hs) / 100.0
    # centering constants: league mean residual (non-garbage) == league mean same-season RAPM, per side
    own_o = np.mean([pd.Series(Pn[c]).map(Ro).values[~garb] for c in OFF]); own_d = np.mean([pd.Series(Pn[c]).map(Rd).values[~garb] for c in DEF])
    co_cur = dict(zip(cur["players"], cur["o"])); cd_cur = dict(zip(cur["players"], cur["d"]))
    tgt_o = np.mean([pd.Series(Pn[c]).map(co_cur).values[~garb] for c in OFF]); tgt_d = np.mean([pd.Series(Pn[c]).map(cd_cur).values[~garb] for c in DEF])
    mean_off_unc = 100 * base0[~garb].mean() + own_o; mean_def_unc = -100 * base0[~garb].mean() + own_d
    c_off = (tgt_o - mean_off_unc) / 100; c_def = (tgt_d - mean_def_unc) / 100
    # ---------------- unit rows: (possession, player on the floor)
    gid = p.game_id.astype(str).values; period = p.period.values; t = p.sec_left.values; m_off = p.margin_start.values
    started = set(zip(pg.game_id[pg.started], pg.team[pg.started], pg.player[pg.started]))
    frames = []
    for side, cols, team, opp, sgn, cc in ((0, OFF, off, dfn, 1, c_off), (1, DEF, dfn, off, -1, c_def)):
        m = sgn * m_off; home = (hs * sgn) > 0
        isb2b = np.array([b2b[k] for k in zip(gid, team)]); parity = np.array([par[k] for k in zip(gid, team)])
        tier = pd.Series(opp).map(tier_code).values
        base = sgn * base0 + cc
        clutch = ctx.clutch.values
        flags = np.column_stack([np.ones(len(p), bool), home, ~home, isb2b, (period <= 3) & (m <= -MID_MARGIN), (period <= 3) & (m >= MID_MARGIN),
                                 clutch, clutch & (m < 0), clutch & (m >= 0), ctx.high.values])
        tb = np.where(period <= 3, 0, np.where((period == 4) & (t > 360), 1, 2))
        sb = np.select([m <= -11, m <= -6, m <= -1, m == 0, m <= 5, m <= 10], [0, 1, 2, 3, 4, 5], 6)
        for c in cols:
            pl = Pn[c]
            role = np.array([k in started for k in zip(gid, team, pl)])
            f = pd.DataFrame({"player": pl, "team": team, "role": np.where(role, "start", "bench"), "parity": parity, "side": side, "tier": tier,
                              "base": base, "lev": lev, "garb": garb, "tb": tb, "sb": sb})
            for j, nm in enumerate(SITS):
                f[nm] = flags[:, j]
            frames.append(f)
    u = pd.concat(frames, ignore_index=True)
    for c in ["player", "team", "role"]:
        u[c] = u[c].astype("category")
    u["one"] = 1; u["b2"] = u.base ** 2
    lbvin = u.assign(po=(u.side == 0) * 1, pd_=(u.side == 1) * 1, lo=u.lev * (u.side == 0), ld=u.lev * (u.side == 1)) \
        .groupby(["player", "team", "role"], observed=True)[["po", "pd_", "lo", "ld"]].sum().reset_index() \
        .rename(columns={"po": "poss_off", "pd_": "poss_def", "lo": "lev_off", "ld": "lev_def"})
    ng = u[~u.garb]
    key = ["player", "team", "role", "parity", "side"]
    agg = lambda df, by: df.groupby(by, observed=True).agg(n=("one", "sum"), s1=("base", "sum"), s2=("b2", "sum"), lev=("lev", "sum")).reset_index()
    sit = pd.concat([agg(ng[ng[nm]], key + ["tier"]).assign(sit=nm) for nm in SITS], ignore_index=True)
    cell = agg(ng, key + ["tb", "sb"])
    own = pd.DataFrame({"player": list(Ro), "o_used": [Ro[k] for k in Ro], "d_used": [Rd[k] for k in Ro], "src": [src[k] for k in Ro]})
    checks = {"season": s, "lg_ppp": float(lg), "home_term": cur["home"], "uncentered_mean_resid_off_per100": float(mean_off_unc), "uncentered_mean_resid_def_per100": float(mean_def_unc),
              "target_mean_o": float(tgt_o), "target_mean_d": float(tgt_d), "center_off": float(100 * c_off), "center_def": float(100 * c_def),
              "sd_base": float(base0[~garb].std()), "share_units_prev_rating": float(np.mean([pd.Series(Pn[c]).map(src).eq("prev").mean() for c in OFF]))}
    for df in (roles, lbvin, sit, cell, own):
        df["season"] = s
    save({"roles": roles, "lbvin": lbvin, "sit": sit, "cell": cell, "own": own, "teamdef": td.reset_index().assign(season=s), "checks": checks}, f"slices_{s}.pkl")
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in checks.items()}, "roles", len(roles), "bench-eligible", int(roles.bench_eligible.sum()), flush=True)


if __name__ == "__main__":
    rapm = load("rapm.pkl")
    todo = sys.argv[1:] or SEASONS
    for si, s in enumerate(SEASONS):
        if s in todo:
            build(si, rapm)
