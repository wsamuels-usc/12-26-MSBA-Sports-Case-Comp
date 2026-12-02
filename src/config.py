"""Project-wide settings: seasons, paths, and every tunable threshold.

Every other module imports from here, so changing a definition (e.g. the bench-eligibility
cutoffs) happens in exactly one place. See CLAUDE.md "Core definitions" for the reasoning.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- seasons
#: Every season the project will eventually cover (SPEC 6.6).
ALL_SEASONS: list[str] = [f"{y}-{str(y + 1)[-2:]}" for y in range(2014, 2026)]  # 2014-15 .. 2025-26

#: Seasons the pipeline processes right now. We build and validate on 2023-24 first.
SEASONS: list[str] = ["2023-24"]

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ALIAS_FILE = ROOT / "src" / "player_aliases.csv"


def raw_path(season: str) -> Path:
    """Path of one season's compressed raw file, e.g. '2023-24' -> data/raw/2023-2024_combined_stats.csv.gz."""
    start = int(season[:4])
    return RAW_DIR / f"{start}-{start + 1}_combined_stats.csv.gz"


def season_dir(season: str) -> Path:
    """Folder holding one season's processed tables (created on demand)."""
    path = PROCESSED_DIR / season
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- game structure
PERIOD_SECONDS = 720      # quarters
OT_SECONDS = 300          # each overtime period
GAME_ID_WIDTH = 10        # NBA game ids are 10 chars; raw files sometimes drop leading zeros

#: Game phase from the game_id prefix (CLAUDE.md quirk 2). Never use the data_set label.
PHASE_BY_PREFIX = {"002": "regular", "004": "playoffs", "005": "play_in", "006": "cup_final"}
REGULAR_SEASON_GAMES = 1230

# --------------------------------------------------------------------------- roles
BENCH_PCT_MIN = 0.50      # share of games off the bench to count as a bench player
MIN_GP = 40               # minimum regular-season games for that team
MIN_MPG = 15.0            # minimum minutes per game for that team

# --------------------------------------------------------------------------- small samples (SPEC 6.5)
MIN_POSSESSIONS = 50      # grey out splits below this
