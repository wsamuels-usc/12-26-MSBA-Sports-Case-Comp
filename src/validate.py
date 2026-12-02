"""Validation checks from CLAUDE.md. Each phase must pass its checks before later phases build on it.

Every check returns a :class:`Check` (name, passed, detail) so the pipeline can print a table and the tests can assert.
Checks read the processed files from disk, so they validate exactly what later phases (and the app) will use.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.clean import game_length_seconds

LINEUP_IDS = [f"away_{i}" for i in range(1, 6)] + [f"home_{i}" for i in range(1, 6)]


@dataclass
class Check:
    """Outcome of one validation check."""
    name: str
    passed: bool
    detail: str


def load_phase1(season: str) -> dict[str, pd.DataFrame]:
    """Read the Phase 1 outputs for one season."""
    d = config.season_dir(season)
    return {
        "events": pd.read_parquet(d / "events_clean.parquet"),
        "player_games": pd.read_parquet(d / "player_games.parquet"),
        "player_roles": pd.read_parquet(d / "player_roles.parquet"),
        "players": pd.read_parquet(d / "players.parquet"),
    }


def phase1_checks(season: str) -> list[Check]:
    """All Phase 1 checks for one season: game counts, team minutes, final scores, starters, ordering, identity."""
    t = load_phase1(season)
    ev, pg = t["events"], t["player_games"]
    out: list[Check] = []

    # 1. Regular-season game counts.
    games = ev.drop_duplicates("game_id")
    rs = games[games["phase"] == "regular"]
    per_team = pd.concat([rs["away_team"], rs["home_team"]]).value_counts()
    out.append(Check("regular-season games = 1,230 (82 per team)",
                     len(rs) == config.REGULAR_SEASON_GAMES and per_team.nunique() == 1 and per_team.iloc[0] == 82,
                     f"{len(rs)} games; per-team range {per_team.min()}-{per_team.max()}; "
                     f"all phases: {games['phase'].value_counts().to_dict()}"))

    # 2. Each team's minutes per game = 240 (+25 per OT).
    length = ev.groupby("game_id")["period"].max().pipe(game_length_seconds)
    team_sec = (pg.groupby(["game_id", "team"])["minutes"].sum() * 60).round().astype(int).reset_index(name="sec")
    team_sec["expected"] = 5 * team_sec["game_id"].map(length)
    bad = team_sec[team_sec["sec"] != team_sec["expected"]]
    out.append(Check("team minutes = 240/game (+25 per OT)", bad.empty,
                     f"{len(team_sec) - len(bad)}/{len(team_sec)} team-games exact"
                     + ("" if bad.empty else f"; first bad: {bad.head(3).to_dict('records')}")))

    # 3. Points from events = final score, for both teams in every game.
    last = ev.groupby("game_id").tail(1).set_index("game_id")
    pts = ev[ev["points"] > 0].groupby(["game_id", "team"])["points"].sum()
    away_ok = last.apply(lambda r: pts.get((r.name, r["away_team"]), 0) == r["away_score"], axis=1)
    home_ok = last.apply(lambda r: pts.get((r.name, r["home_team"]), 0) == r["home_score"], axis=1)
    n_ok = int((away_ok & home_ok).sum())
    out.append(Check("points from events = final score", n_ok == len(last), f"{n_ok}/{len(last)} games match"))

    # 4. Exactly five starters per team-game.
    st = pg[pg["started"]].groupby(["game_id", "team"]).size()
    out.append(Check("5 starters per team-game", bool((st == 5).all()) and len(st) == 2 * len(games),
                     f"{int((st == 5).sum())}/{2 * len(games)} team-games have exactly 5"))

    # 5. Events time-ordered within each game.
    backwards = (ev["game_s"].diff() < 0) & ev["game_id"].eq(ev["game_id"].shift())
    out.append(Check("events time-ordered within game", not backwards.any(), f"{int(backwards.sum())} rows go backwards"))

    # 6. Every on-court slot has a player id; nobody is on both teams of a game or twice in one lineup.
    full = ev[ev["lineup_ok"]]
    missing = int(full[LINEUP_IDS].isna().sum().sum())
    dup_in_row = int((full[LINEUP_IDS].nunique(axis=1) < 10).sum())
    both = pg.groupby(["game_id", "player_id"])["team"].nunique()
    out.append(Check("lineup ids complete and consistent", missing == 0 and dup_in_row == 0 and (both <= 1).all(),
                     f"missing ids {missing}; rows with a repeated id {dup_in_row}; "
                     f"players on both teams of a game {int((both > 1).sum())}"))

    # 7. Event name columns resolved to ids.
    name_cols = ["player", "assist", "steal", "block", "entered", "left", "opponent"]
    has_name = sum(int(ev[f"{c}_name"].notna().sum()) for c in name_cols)
    has_id = sum(int((ev[f"{c}_name"].notna() & ev[f"{c}_id"].notna()).sum()) for c in name_cols)
    out.append(Check("event names resolved to ids", has_id == has_name, f"{has_id}/{has_name} names have an id"))

    # 8. Identity report written.
    rep = config.season_dir(season) / "identity_report.csv"
    out.append(Check("identity report written", rep.exists(),
                     pd.read_csv(rep)["kind"].value_counts().to_dict().__repr__() if rep.exists() else "missing"))
    return out


def print_checks(season: str, phase: str, checks: list[Check]) -> bool:
    """Print a PASS/FAIL table; return True when every check passed."""
    print(f"\n=== {season} · {phase} validation ===")
    for c in checks:
        print(f"[{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.detail}")
    ok = all(c.passed for c in checks)
    print(f"--> {'ALL PASSED' if ok else 'FAILURES'}")
    return ok


# ----------------------------------------------------------------------------------------------- Phase 2
def load_phase2(season: str) -> dict[str, pd.DataFrame]:
    """Read the Phase 2 outputs for one season."""
    d = config.season_dir(season)
    names = ["possessions", "stints", "team_games", "team_ratings", "opponent_tiers", "formula_possessions"]
    return {n: pd.read_parquet(d / f"{n}.parquet") for n in names}


def phase2_checks(season: str) -> list[Check]:
    """Phase 2 checks: possession counts, formula agreement, points conservation, alternation, stints, DRtg ranking."""
    t, p1 = load_phase2(season), load_phase1(season)
    poss, stints, tg, tr = t["possessions"], t["stints"], t["team_games"], t["team_ratings"]
    ev, pg = p1["events"], p1["player_games"]
    out: list[Check] = []
    rs = tg[tg["phase"] == "regular"]

    # 1. Possessions per team-game.
    per_team = rs.groupby("team")["poss_off"].mean()
    out.append(Check("possessions per team-game in 95-110",
                     95 <= rs["poss_off"].mean() <= 110 and per_team.between(95, 110).all(),
                     f"mean {rs['poss_off'].mean():.1f}; team averages {per_team.min():.1f}-{per_team.max():.1f}"))

    # 2. Event-counted vs formula possessions.
    f = t["formula_possessions"].merge(tg[["game_id", "team", "phase", "poss_off"]], on=["game_id", "team"])
    f = f[f["phase"] == "regular"]
    # CLAUDE.md formula (player OREB only): correlation check, as documented (r ~ 0.93 in 2025-26).
    r = np.corrcoef(f["poss_formula"], f["poss_off"])[0, 1]
    out.append(Check("event count vs CLAUDE.md formula: team-game r >= 0.9", r >= 0.9,
                     f"r = {r:.3f}; mean events {f['poss_off'].mean():.1f} vs formula {f['poss_formula'].mean():.1f} "
                     f"(formula ignores live team offensive rebounds, {f['team_oreb'].mean():.1f} per team-game)"))
    # Same formula also subtracting live team offensive rebounds: levels must agree within 2% for every team-season.
    r2 = np.corrcoef(f["poss_formula_all_oreb"], f["poss_off"])[0, 1]
    gap = (f.groupby("team")["poss_off"].sum() / f.groupby("team")["poss_formula_all_oreb"].sum() - 1).abs()
    out.append(Check("event count vs formula incl. team OREB: every team-season within 2%", gap.max() <= 0.02,
                     f"r = {r2:.3f}; mean {f['poss_formula_all_oreb'].mean():.1f}; largest team-season gap {100 * gap.max():.2f}%"))

    # 3. Points conserved: possession points = final score.
    last = ev.groupby("game_id").tail(1)
    final = pd.concat([
        last[["game_id", "away_team", "away_score"]].set_axis(["game_id", "team", "final"], axis=1),
        last[["game_id", "home_team", "home_score"]].set_axis(["game_id", "team", "final"], axis=1)])
    m = tg.merge(final, on=["game_id", "team"])
    n_bad = int((m["pts"] != m["final"]).sum())
    out.append(Check("possession points = final score", n_bad == 0 and len(m) == len(final),
                     f"{len(m) - n_bad}/{len(final)} team-games match"))

    # 4. Possessions alternate between teams.
    same = poss["offense"].eq(poss.groupby(["game_id", "period"])["offense"].shift())
    out.append(Check("possessions alternate (same team twice in a row <= 3%)", same.mean() <= 0.03,
                     f"{100 * same.mean():.2f}% of possessions follow one by the same team"))

    # 5. Stints cover the game and conserve points and possessions.
    length = ev.groupby("game_id")["period"].max().pipe(game_length_seconds)
    st_sec = stints.groupby("game_id")["seconds"].sum()
    st_pts = stints["away_pts"].sum() + stints["home_pts"].sum()
    st_poss = stints["away_poss"].sum() + stints["home_poss"].sum()
    ok = (st_sec == length.reindex(st_sec.index)).all() and st_pts == m["final"].sum() and st_poss == len(poss)
    out.append(Check("stints cover all game time, points and possessions", bool(ok),
                     f"{len(stints):,} stints; time exact in {(st_sec == length.reindex(st_sec.index)).sum()}/{len(length)} games; "
                     f"points {st_pts} vs {m['final'].sum()}; possessions {st_poss} vs {len(poss)}"))

    # 6. Every possession has 10 players and valid starter counts.
    ids = [f"off_{i}" for i in range(1, 6)] + [f"def_{i}" for i in range(1, 6)]
    full = poss[ids].notna().all(axis=1).all()
    rng = poss["off_starters"].between(0, 5).all() and poss["def_starters"].between(0, 5).all()
    out.append(Check("possession lineups complete; starters on floor 0-5", bool(full and rng),
                     f"opposing starters faced, by possession: mean {poss['def_starters'].mean():.2f}"))

    # 7. DRtg ranking: event method agrees with the formula method; top/bottom listed for the plausibility check.
    fr = f.groupby("team").agg(poss=("poss_formula", "sum"))
    opp = tg[tg["phase"] == "regular"].groupby("team")["opp_pts"].sum()
    drtg_formula = 100 * opp / fr["poss"]
    rs_tr = tr.set_index("team")
    rho = rs_tr["DRtg"].rank().corr(drtg_formula.rank())
    top = ", ".join(f"{k} {v:.1f}" for k, v in rs_tr["DRtg"].nsmallest(5).items())
    bot = ", ".join(f"{k} {v:.1f}" for k, v in rs_tr["DRtg"].nlargest(5).items())
    out.append(Check("DRtg ranking: event vs formula rank corr >= 0.95", rho >= 0.95,
                     f"rank corr {rho:.3f}. Best: {top}. Worst: {bot}"))

    # 8. Opponent tiers: each team sees 10 / 10 / 9 opponents.
    tiers = t["opponent_tiers"].groupby("team")["opp_def_tier"].value_counts().unstack()
    out.append(Check("opponent defense tiers are 10/10/9 per team",
                     bool((tiers["top10"] == 10).all() and (tiers["mid10"] == 10).all() and (tiers["bottom"] == 9).all()),
                     f"{len(tiers)} teams"))

    # Context (CLAUDE.md core definitions): bench players face fewer opposing starters.
    oc = []
    for side, team_col, st_col in [("off", "offense", "def_starters"), ("def", "defense", "off_starters")]:
        for i in range(1, 6):
            oc.append(poss[["game_id", team_col, f"{side}_{i}", st_col]].set_axis(["game_id", "team", "player_id", "opp_st"], axis=1))
    oc = pd.concat(oc).merge(pg[["game_id", "team", "player_id", "started"]], on=["game_id", "team", "player_id"])
    by_role = oc.groupby("started")["opp_st"].agg(["mean", lambda s: (s >= 4).mean()])
    out.append(Check("context: opposing starters faced (bench vs starters)", True,
                     f"bench {by_role.loc[False, 'mean']:.2f} vs starters {by_role.loc[True, 'mean']:.2f} on average; "
                     f"share of possessions vs 4+ starters: bench {100 * by_role.iloc[0, 1]:.0f}% vs starters {100 * by_role.iloc[1, 1]:.0f}%"))
    return out


# ----------------------------------------------------------------------------------------------- filter table
def filter_table_checks(season: str) -> list[Check]:
    """Conservation checks for the filter table: every count must add back up to the team and league totals, and the
    overlapping slices (situations, strong/weak defenders) must nest correctly."""
    from src.filter_table import OPP_DEF_TIERS

    d = config.season_dir(season)
    ft_all = pd.read_parquet(d / "filter_table.parquet")
    tg = pd.read_parquet(d / "team_games.parquet")
    pg = pd.read_parquet(d / "player_games.parquet")
    rs = tg[tg["phase"] == "regular"]
    # Every possession exactly once: the "all, including garbage time" slice, team-defense tiers only.
    ft = ft_all[(ft_all["situation"] == "all_garbage") & ft_all["opp_def"].isin(OPP_DEF_TIERS)]
    on, off = ft[ft["onoff"] == "on"], ft[ft["onoff"] == "off"]
    out: list[Check] = []

    team_on = on.groupby("team")[["poss_o", "poss_d", "pts_for", "pts_against"]].sum()
    team = rs.groupby("team")[["poss_off", "poss_def", "pts", "opp_pts"]].sum()
    ok = (team_on["poss_o"] == 5 * team["poss_off"]).all() and (team_on["poss_d"] == 5 * team["poss_def"]).all() \
        and (team_on["pts_for"] == 5 * team["pts"]).all() and (team_on["pts_against"] == 5 * team["opp_pts"]).all()
    out.append(Check("on-court rows = 5 x team possessions and points", bool(ok), f"{len(team_on)} teams"))

    played = pg[pg["phase"] == "regular"]  # same definition as the filter table: everyone in a lineup that game
    exp = played.merge(rs[["game_id", "team", "poss_off"]], on=["game_id", "team"]).groupby(["player_id", "team"])["poss_off"].sum()
    got = ft.groupby(["player_id", "team"])["poss_o"].sum()
    bad = int((exp.reindex(got.index) != got).sum())
    out.append(Check("on + off = team possessions in games played", bad == 0, f"{len(got) - bad}/{len(got)} player-teams exact"))

    pts_ok = int(on["pts"].sum()) == int(rs["pts"].sum())
    out.append(Check("individual points sum to league total", pts_ok, f"{int(on['pts'].sum())} vs {int(rs['pts'].sum())}"))
    exp_sec = int(round(played["minutes"].sum() * 60))
    out.append(Check("on-court seconds = player minutes", int(on["seconds"].sum()) == exp_sec,
                     f"{on['seconds'].sum() / 60:,.0f} vs {exp_sec / 60:,.0f} player-minutes"))

    # Overlapping slices nest: all = home + away; clutch and others within all; strong/weak within the tiers.
    tiers_only = ft_all[ft_all["opp_def"].isin(OPP_DEF_TIERS)]
    by_sit = tiers_only[tiers_only["onoff"] == "on"].groupby("situation")[["poss_o", "seconds"]].sum()
    nest = (by_sit.loc["home"] + by_sit.loc["away"] == by_sit.loc["all"]).all() and \
        (by_sit.drop(["all_garbage"]) <= by_sit.loc["all_garbage"]).all().all() and \
        (by_sit.drop(["all", "all_garbage", "home", "away"]) <= by_sit.loc["all"]).all().all()
    a = ft_all[(ft_all["situation"] == "all") & (ft_all["onoff"] == "on")].groupby("opp_def")["poss_o"].sum()
    dshare = (a.get("strong", 0) + a.get("weak", 0)) / a[OPP_DEF_TIERS].sum()
    out.append(Check("situation and defender slices nest correctly", bool(nest) and 0.3 <= dshare <= 0.7,
                     f"garbage time = {100 * (1 - by_sit.loc['all', 'poss_o'] / by_sit.loc['all_garbage', 'poss_o']):.1f}% "
                     f"of possessions; strong+weak defenders cover {100 * dshare:.0f}% of the rest"))
    out.append(Check("filter table size < 50 MB", (d / "filter_table.parquet").stat().st_size < 50e6,
                     f"{len(ft_all):,} rows, {(d / 'filter_table.parquet').stat().st_size / 1e6:.1f} MB"))
    return out


# ----------------------------------------------------------------------------------------------- Phase 3
def phase3_checks(season: str) -> list[Check]:
    """Phase 3 checks: WP model quality and sanity, leverage scaling, and the situation tags."""
    from src.wp_model import WPModel

    d = config.season_dir(season)
    model = WPModel.load()
    rep = model.meta["report"]
    poss = pd.read_parquet(d / "possessions.parquet")
    c = pd.read_parquet(d / "possession_context.parquet").merge(
        poss[["poss_id", "phase", "period", "offense", "defense", "home_team"]], on="poss_id")
    rs = c[c["phase"] == "regular"]
    out: list[Check] = []

    # 1. Held-out accuracy: beats a margin-only model and is well calibrated.
    out.append(Check("WP model: held-out Brier beats margin-only model; calibration gap <= 3 pts",
                     rep["brier_test"] < rep["brier_margin_only"] and rep["max_calibration_gap"] <= 0.03,
                     f"Brier {rep['brier_test']:.3f} vs margin-only {rep['brier_margin_only']:.3f} (coin flip 0.250); "
                     f"last 5 min {rep['brier_test_last5']:.3f} vs {rep['brier_margin_only_last5']:.3f}; "
                     f"largest bin gap {100 * rep['max_calibration_gap']:.1f} pts on {rep['test_games']} held-out games"))

    # 2. Basketball sanity: WP rises with the lead and as time runs out with a lead.
    m = np.arange(-15, 16)
    mono = all((np.diff(model.wp(m, np.full(len(m), s), np.ones(len(m)))) > 0).all() for s in [2880, 720, 60])
    tip = float(model.wp(0, 2880, 1)[0])
    late = float(model.wp(3, 30, 1)[0])
    early = float(model.wp(3, 2400, 1)[0])
    out.append(Check("WP sanity: rises with lead; a lead is safer late", mono and 0.5 < tip < 0.6 and late > 0.85 > early,
                     f"home with ball at tip {tip:.3f}; up 3 with ball: 0:30 left {late:.3f} vs 40:00 left {early:.3f}"))

    # 3. Leverage: averages 1, clutch far above, garbage near 0.
    lev = rs.groupby("clutch")["leverage"].mean()
    gar = rs.loc[rs["garbage"], "leverage"].mean()
    out.append(Check("leverage: mean 1; clutch >= 2x other; garbage < 0.2",
                     abs(rs["leverage"].mean() - 1) < 1e-4 and lev[True] >= 2 * lev[False] and gar < 0.2,
                     f"mean {rs['leverage'].mean():.2f}; clutch {lev[True]:.2f} vs other {lev[False]:.2f}; garbage {gar:.2f}"))

    # 4. Every possession tagged, nothing missing.
    out.append(Check("every possession tagged", len(c) == len(poss) and not c.isna().any().any(),
                     f"{len(c):,} of {len(poss):,} possessions"))

    # 5. Shares of each situation are plausible.
    share = {k: 100 * rs[k].mean() for k in ["garbage", "clutch", "high_lev", "bench_stretch"]}
    ok = 2 <= share["garbage"] <= 15 and 2 <= share["clutch"] <= 8 and 19 <= share["high_lev"] <= 21
    out.append(Check("situation shares plausible", ok, "; ".join(f"{k} {v:.1f}%" for k, v in share.items())))

    # 6. Team flags are consistent between the two sides.
    cons = ((c["off_home"] ^ c["def_home"]).all()
            and ((c["off_clutch_lead"] | c["off_clutch_trail"]) == c["clutch"]).all()
            and (~c["off_clutch_trail"] | c["def_clutch_lead"]).all()
            and (c["off_home"] == c["offense"].eq(c["home_team"])).all()
            and not (c["off_after_run"] & c["def_after_run"]).any())
    out.append(Check("team flags consistent between offense and defense", bool(cons), "home/away, clutch lead/trail, runs"))

    # 7. Back-to-backs and runs: plausible counts.
    games = poss[poss["phase"] == "regular"].drop_duplicates("game_id")[["game_id", "away_team", "home_team"]]
    first = c[c["phase"] == "regular"].merge(poss[["poss_id", "game_id"]], on="poss_id").drop_duplicates("game_id")
    b2b = pd.concat([first.loc[first["off_b2b"], "offense"], first.loc[first["def_b2b"], "defense"]]).value_counts()
    b2b = b2b.reindex(sorted(set(games["away_team"])), fill_value=0)
    runs = (rs["off_after_run"] | rs["def_after_run"]).sum() / config.RUN_WINDOW / len(games)
    out.append(Check("back-to-backs per team 8-22; runs per game plausible",
                     bool(b2b.between(8, 22).all()) and 0.5 <= runs <= 6,
                     f"back-to-back 2nd games per team {b2b.min()}-{b2b.max()} (mean {b2b.mean():.1f}); "
                     f"{runs:.1f} opponent runs of {config.RUN_POINTS}+ per game"))
    return out


# ----------------------------------------------------------------------------------------------- Phase 4
def phase4_checks(season: str) -> list[Check]:
    """Phase 4 checks: RAPM fit and sanity, agreement with team results, LBV, replacement level, splits, stability,
    and a smell test of the top and bottom names."""
    import json

    d = config.season_dir(season)
    est = pd.read_parquet(d / "rapm.parquet")
    log = json.loads((d / "rapm_log.json").read_text())
    pm = pd.read_parquet(d / "player_metrics.parquet")
    roles = pd.read_parquet(d / "player_roles.parquet")
    tr = pd.read_parquet(d / "team_ratings.parquet").set_index("team")
    stab = pd.read_csv(d / "stability.csv")
    boot = pd.read_parquet(d / "rapm_boot.parquet")
    ov = est[est["context"] == "overall"].set_index("player_id")
    out: list[Check] = []

    # 1. Lambda chosen by cross-validation, inside the grid; every context fitted.
    ctx_l = {k: v["lambda"] for k, v in log.items() if isinstance(v, dict) and "lambda" in v}
    out.append(Check("RAPM lambda by cross-validation, inside the grid",
                     not log["overall"]["at_grid_edge"] and set(est["context"]) == {"overall", "high_lev", "vs_starters", "vs_bench"},
                     f"lambdas {ctx_l}; prior: {log['prior']}"))

    # 2. Intercept and home court plausible; estimates centred on league average.
    w = ov["poss_o"] + ov["poss_d"]
    mo, md = np.average(ov["o"], weights=w), np.average(ov["d"], weights=w)
    ok = 105 <= log["overall"]["intercept"] <= 125 and 0 < log["overall"]["home_per_100"] < 5 and abs(mo) < 0.5 and abs(md) < 0.5
    out.append(Check("RAPM intercept, home court and centring plausible", ok,
                     f"intercept {log['overall']['intercept']:.1f} pts/100; home {log['overall']['home_per_100']:+.2f}/100; "
                     f"possession-weighted mean o {mo:+.2f}, d {md:+.2f}"))

    # 3. Players' RAPM adds up to team results.
    pm["share"] = (pm["judged_poss_o"].fillna(0) + pm["judged_poss_d"].fillna(0))
    full = pd.read_parquet(d / "lbv_inputs.parquet").groupby(["player_id", "team"])[["poss_o", "poss_d"]].sum().sum(axis=1)
    x = full.rename("poss").reset_index().merge(ov["net"].reset_index(), on="player_id")
    team_sum = x.groupby("team").apply(lambda g: (g["poss"] * g["net"]).sum() / g["poss"].sum() * 5, include_groups=False)
    r = float(team_sum.corr(tr["Net"].reindex(team_sum.index)))
    out.append(Check("team sum of player RAPM tracks team net rating (r >= 0.8)", r >= 0.8, f"r = {r:.2f} across {len(team_sum)} teams"))

    # 4. RAPM agrees in direction with raw on-court results for big-minute players.
    big = pm[pm["on_poss"] >= 3000]
    r2 = float(big["rapm_net"].corr(big["on_net"]))
    out.append(Check("RAPM vs raw on-court net (3,000+ possessions) r >= 0.5", r2 >= 0.5, f"r = {r2:.2f} over {len(big)} player-teams"))

    # 5. Replacement level and LBV ranges.
    repl = log["replacement"]
    rnet = repl["o"] + repl["d"]
    has = pm[pm["lbv"].notna()]
    inside = ((has["lbv"] >= has["lbv_lo"] - 1e-9) & (has["lbv"] <= has["lbv_hi"] + 1e-9)).mean()
    out.append(Check("replacement level below average; LBV inside its range for >= 90%",
                     -4 < rnet < 0 and inside >= 0.9 and boot["b"].nunique() == config.RAPM_BOOTSTRAP,
                     f"replacement net {rnet:+.2f}/100 ({log['replacement_rule']}); LBV inside its "
                     f"{config.LBV_INTERVAL[0]}-{config.LBV_INTERVAL[1]}th pct range for {100 * inside:.0f}% of player-teams"))

    # 6. Metrics table complete for bench-eligible players.
    bench = pm[pm["group"] == "bench"]
    ok = len(pm) == len(roles) and bench[["lbv", "lbv_lo", "lbv_hi", "verdict", "rapm_net"]].notna().all().all()
    out.append(Check("metrics table: one row per player-team; every bench player has LBV, range, verdict", bool(ok),
                     f"{len(pm)} player-teams, {len(bench)} bench-eligible; split shrinkage k = {log['split_prior_poss']:,.0f} possessions"))

    # 7. Stability report.
    n_noisy = int(stab["noisy"].sum())
    out.append(Check("stability check reported", len(stab) > 10,
                     f"{stab['method'].iloc[0]}: {len(stab)} metrics, {n_noisy} flagged noisy "
                     f"({', '.join(stab.loc[stab['noisy'], 'metric'].head(8))}{'...' if n_noisy > 8 else ''})"))

    # 8. Smell test (for a human to read).
    top = bench.nlargest(10, "lbv")
    bot = bench.nsmallest(5, "lbv")
    fmt = lambda df: ", ".join(f"{n} ({t}) {v:+.1f}" for n, t, v in zip(df["display_name"], df["team"], df["lbv"]))
    best = ov.join(roles.groupby("player_id")["display_name"].first()).nlargest(8, "net")
    out.append(Check("smell test: top and bottom names (read them)", True,
                     f"Top bench LBV: {fmt(top)}. Bottom: {fmt(bot)}. Top overall RAPM: "
                     + ", ".join(f"{n} {v:+.1f}" for n, v in zip(best["display_name"], best["net"]))))
    return out
