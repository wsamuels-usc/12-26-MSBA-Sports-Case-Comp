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
