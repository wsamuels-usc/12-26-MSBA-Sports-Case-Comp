"""Pipeline entry point: ``python -m src.pipeline`` (seasons come from ``src/config.py``).

Processes one season at a time and validates each phase before moving on. A season whose raw file has not changed
since its last successful run is skipped unless ``--force`` is given (SPEC 6.6).

Examples::

    python -m src.pipeline                      # every season in config.SEASONS
    python -m src.pipeline --seasons 2023-24 --force
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from src import config, validate
from src.clean import load_raw, normalize_events
from src.identity import assign_ids, build_players, update_registry
from src.possessions import build_possessions, formula_possessions, tag_possessions
from src.ratings import opponent_defense_tiers, team_points, team_ratings
from src.clean import game_length_seconds
from src.stints import build_stints
from src.filter_table import build_filter_table
from src.roles import build_player_games, build_player_roles
from src.situations import tag_context
from src.wp_model import WPModel, calibration_figure, fit_wp_model, training_rows
from src import metrics, rapm, stability

PIPELINE_VERSION = "phase2-v1"  # bump when a code change should force every season to rebuild


def _fingerprint(season: str) -> dict:
    """What a processed season depends on: the raw file's size/mtime, the alias table, and the pipeline version."""
    raw = config.raw_path(season).stat()
    alias = config.ALIAS_FILE.stat().st_mtime if config.ALIAS_FILE.exists() else 0
    return {"raw_size": raw.st_size, "raw_mtime": raw.st_mtime, "alias_mtime": alias, "version": PIPELINE_VERSION}


def run_phase1(season: str) -> bool:
    """Clean, assign player ids, build player_games / player_roles, write them, and validate. Returns pass/fail."""
    t0 = time.time()
    out = config.season_dir(season)
    ev = normalize_events(load_raw(season), season)
    game_map, players, report = build_players(ev, season)
    ev = assign_ids(ev, game_map)
    pg = build_player_games(ev, season)
    roles = build_player_roles(pg, players)

    ev.to_parquet(out / "events_clean.parquet", index=False)
    players.to_parquet(out / "players.parquet", index=False)
    pg.to_parquet(out / "player_games.parquet", index=False)
    roles.to_parquet(out / "player_roles.parquet", index=False)
    report.to_csv(out / "identity_report.csv", index=False)
    update_registry(players)
    print(f"{season}: phase 1 built in {time.time() - t0:.0f}s "
          f"({len(ev):,} events, {len(players)} players, {int(roles['bench_eligible'].sum())} bench-eligible)")
    return validate.print_checks(season, "Phase 1", validate.phase1_checks(season))


def run_phase2(season: str) -> bool:
    """Possessions, stints, team ratings and opponent tiers from the Phase 1 tables; write and validate."""
    t0 = time.time()
    out = config.season_dir(season)
    ev = pd.read_parquet(out / "events_clean.parquet")
    pg = pd.read_parquet(out / "player_games.parquet")
    ev = tag_possessions(ev)
    poss = build_possessions(ev, pg)
    stints = build_stints(ev)
    tg = team_points(poss)
    length = ev.groupby("game_id")["period"].max().pipe(game_length_seconds)

    ev.to_parquet(out / "events_tagged.parquet", index=False)
    poss.to_parquet(out / "possessions.parquet", index=False)
    stints.to_parquet(out / "stints.parquet", index=False)
    tg.to_parquet(out / "team_games.parquet", index=False)
    team_ratings(tg, length).to_parquet(out / "team_ratings.parquet", index=False)
    opponent_defense_tiers(tg).to_parquet(out / "opponent_tiers.parquet", index=False)
    formula_possessions(ev).to_parquet(out / "formula_possessions.parquet", index=False)
    print(f"{season}: phase 2 built in {time.time() - t0:.0f}s ({len(poss):,} possessions, {len(stints):,} stints)")
    return validate.print_checks(season, "Phase 2", validate.phase2_checks(season))


def fit_wp(seasons: list[str]) -> WPModel:
    """Phase 3a: fit one WP model on the regular-season possessions of every season given (SPEC 6.6 exclusions
    apply), save it with its held-out report, and draw the calibration figure for docs/methodology.md."""
    t0 = time.time()
    poss = pd.concat([pd.read_parquet(config.season_dir(s) / "possessions.parquet") for s in seasons])
    tg = pd.concat([pd.read_parquet(config.season_dir(s) / "team_games.parquet") for s in seasons])
    model, report = fit_wp_model(training_rows(poss, tg))
    model.save()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    calibration_figure(report, model, config.FIGURES_DIR / "wp_calibration.png")
    print(f"WP model fit on {model.meta['games']:,} games / {model.meta['possessions']:,} possessions "
          f"({', '.join(model.meta['seasons'])}) in {time.time() - t0:.0f}s; held-out Brier {report['brier_test']:.3f}")
    return model


def run_phase3(season: str, model: WPModel) -> bool:
    """Phase 3b: tag every possession of the season with WP, leverage and game situations; write and validate."""
    out = config.season_dir(season)
    poss = pd.read_parquet(out / "possessions.parquet")
    tag_context(poss, model).to_parquet(out / "possession_context.parquet", index=False)
    return validate.print_checks(season, "Phase 3", validate.phase3_checks(season))


def _previous(season: str, back: int = 1) -> str:
    y = int(season[:4]) - back
    return f"{y}-{str(y + 1)[-2:]}"


def run_phase4(season: str) -> bool:
    """Phase 4: RAPM (four contexts, bootstrap), replacement level, LBV, situational splits, the metrics table,
    the filter table (SPEC 6.0, built last because one opponent filter uses RAPM) and the stability check."""
    t0 = time.time()
    out = config.season_dir(season)
    read = lambda name, s=season: pd.read_parquet(config.season_dir(s) / f"{name}.parquet")
    poss, ctx, pg, tiers, roles = read("possessions"), read("possession_context"), read("player_games"), \
        read("opponent_tiers"), read("player_roles")

    # ---- RAPM: this season at weight 1, earlier processed seasons down-weighted (config.RAPM_DECAY); prior = the
    # previous season's estimate when it exists (SPEC 3 Phase 4, 6.6).
    rows = [rapm.rapm_rows(poss, ctx)]
    weights = [np.ones(len(rows[0]))]
    used = {season: 1.0}
    for back, w in config.RAPM_DECAY.items():
        prev = _previous(season, back)
        if back and (config.season_dir(prev) / "possession_context.parquet").exists():
            r = rapm.rapm_rows(read("possessions", prev), read("possession_context", prev))
            rows.append(r)
            weights.append(np.full(len(r), w))
            used[prev] = w
    prior_file = config.season_dir(_previous(season)) / "rapm.parquet"
    prior = None
    if prior_file.exists():
        pr = pd.read_parquet(prior_file)
        prior = pr[pr["context"] == "overall"].set_index("player_id")[["o", "d"]]
    all_rows = pd.concat(rows, ignore_index=True)
    est, log, draws = rapm.fit_season(all_rows, prior, np.concatenate(weights), bootstrap=config.RAPM_BOOTSTRAP)
    log["seasons_used"] = used
    est["season"] = season
    est.to_parquet(out / "rapm.parquet", index=False)
    draws.to_parquet(out / "rapm_boot.parquet", index=False)
    overall = est[est["context"] == "overall"]
    print(f"{season}: RAPM fit in {time.time() - t0:.0f}s (lambda {log['overall']['lambda']}, {log['players']} players)")

    # ---- situational splits, leverage-weighted possessions, shrinkage constant
    splits, lbv_inputs = metrics.split_counts(poss, ctx, pg, tiers)
    splits.to_parquet(out / "player_splits.parquet", index=False)
    lbv_inputs.to_parquet(out / "lbv_inputs.parquet", index=False)
    rs_ok = poss[poss["phase"] == "regular"].merge(ctx[["poss_id", "garbage"]], on="poss_id")
    var_ppp = float(rs_ok.loc[~rs_ok["garbage"], "off_pts"].var())
    k_est = metrics.estimate_prior_possessions(splits, var_ppp)
    k = round(k_est["k"], -2) if k_est["k"] else config.SPLIT_PRIOR_POSS_DEFAULT
    repl = metrics.replacement_level(overall[["player_id", "o", "d"]], roles)
    repl_draws = metrics.replacement_level(draws, roles)
    log.update({"split_prior_poss": k, "split_prior_estimate": k_est, "replacement": repl.round(3).to_dict(),
                "replacement_rule": f"outside each team's top {config.REPLACEMENT_TOP_N} by minutes"})
    repl_draws.to_parquet(out / "replacement_boot.parquet")
    (out / "rapm_log.json").write_text(json.dumps(log, indent=2, default=float))

    # ---- filter table (strong/weak defenders from the previous season's defense RAPM, else this season's)
    drapm = (prior["d"] if prior is not None else overall.set_index("player_id")["d"])
    ev = read("events_tagged")
    ft = build_filter_table(ev, poss, pg, tiers, ctx, season, drapm)
    ft.to_parquet(out / "filter_table.parquet", index=False)

    # ---- metrics table: one row per player-team (default bench cutoff)
    pm = metrics.player_metrics(roles, overall, splits, lbv_inputs, draws, repl, repl_draws, k,
                                stability.player_rates(ft, roles))
    pm.to_parquet(out / "player_metrics.parquet", index=False)

    # ---- stability: split-half stand-in (one season); season-to-season runs in main() when pairs exist
    stab = stability.split_half(ev, poss, pg, tiers, ctx, roles, rapm.rapm_rows(poss, ctx),
                                log["overall"]["lambda"], season)
    stab.to_csv(out / "stability.csv", index=False)
    print(f"{season}: phase 4 built in {time.time() - t0:.0f}s")
    ok = validate.print_checks(season, "Phase 4", validate.phase4_checks(season))
    return validate.print_checks(season, "Filter table", validate.filter_table_checks(season)) and ok


def main(argv: list[str] | None = None) -> int:
    """Run every phase built so far for the chosen seasons; non-zero exit if any validation fails."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=config.SEASONS, help="override config.SEASONS")
    ap.add_argument("--force", action="store_true", help="rebuild even if the raw file is unchanged")
    args = ap.parse_args(argv)

    all_ok = True
    # Phases 1-2, one season at a time (skipped when the raw file is unchanged).
    for season in args.seasons:
        manifest = config.season_dir(season) / "_manifest.json"
        fp = _fingerprint(season)
        if not args.force and manifest.exists() and json.loads(manifest.read_text()) == fp:
            print(f"{season}: unchanged, skipping (use --force to rebuild)")
            continue
        ok = run_phase1(season) and run_phase2(season)
        if ok:
            manifest.write_text(json.dumps(fp, indent=2))
        all_ok &= ok
    if not all_ok:
        return 1

    # Phase 3: one WP model across all seasons, then tag each season. Always runs (about a minute per season).
    model = fit_wp(args.seasons)
    for season in args.seasons:
        all_ok &= run_phase3(season, model)
    if not all_ok:
        return 1

    # Phase 4, oldest season first so each season can use the previous one as its RAPM prior.
    for season in sorted(args.seasons):
        all_ok &= run_phase4(season)
    pairs = stability.season_pairs(sorted(args.seasons))
    if pairs is None:
        print("Season-to-season stability: needs two consecutive processed seasons (split-half used instead).")
    else:
        pairs.to_csv(config.PROCESSED_DIR / "stability_seasons.csv", index=False)
        print(f"Season-to-season stability written ({pairs['season_to'].nunique()} pairs).")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
