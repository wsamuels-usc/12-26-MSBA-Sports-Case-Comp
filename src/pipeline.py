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
    if not validate.print_checks(season, "Phase 2", validate.phase2_checks(season)):
        return False

    # Filter table for the app (SPEC 6.0), built from the validated Phase 2 tables.
    tiers = pd.read_parquet(out / "opponent_tiers.parquet")
    build_filter_table(ev, poss, stints, pg, tiers, season).to_parquet(out / "filter_table.parquet", index=False)
    return validate.print_checks(season, "Filter table", validate.filter_table_checks(season))


def main(argv: list[str] | None = None) -> int:
    """Run every phase built so far for the chosen seasons; non-zero exit if any validation fails."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=config.SEASONS, help="override config.SEASONS")
    ap.add_argument("--force", action="store_true", help="rebuild even if the raw file is unchanged")
    args = ap.parse_args(argv)

    all_ok = True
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
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
