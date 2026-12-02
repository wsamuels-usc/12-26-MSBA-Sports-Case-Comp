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
FIGURES_DIR = ROOT / "docs" / "figures"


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

# --------------------------------------------------------------------------- Phase 3: context model (SPEC 3, 6.1)
WP_MODEL_FILE = PROCESSED_DIR / "wp_model.json"   # one model pooled over the working seasons
WP_TIME_OFFSET_MIN = 0.25  # minutes added under the square root in the time terms, so t = 0 stays finite
WP_TEST_SHARE = 0.20       # share of games held out to measure the model (Brier score, calibration)
GARBAGE_WP = 0.03          # garbage time: 4th quarter/OT with WP < 3% or > 97%
HIGH_LEVERAGE_Q = 0.80     # "high leverage" = top 20% of the season's possessions by leverage
CLUTCH_SECONDS = 300       # clutch: last 5:00 of the 4th or OT ...
CLUTCH_MARGIN = 5          # ... with the margin within 5
BENCH_STRETCH_SECONDS = 360  # bench-unit stretch: first 6:00 of the 2nd and 4th quarters
MIDGAME_MARGIN = 10        # trailing / leading 10+ in periods 2-3
RUN_POINTS = 8             # an opponent run = 8+ unanswered points ...
RUN_WINDOW = 3             # ... tags the next 3 possessions


def wp_training_excluded(season: str, date) -> bool:
    """Games left out of the WP model's training set only (SPEC 6.6): the 2019-20 bubble restart (July 2020 on,
    neutral court) and all of 2020-21 (mostly empty arenas). The model is still applied to these games."""
    if season == "2020-21":
        return True
    return season == "2019-20" and str(date)[:7] >= "2020-07"

# --------------------------------------------------------------------------- Phase 4: impact metrics (SPEC 3, 2)
RAPM_LAMBDAS = [250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 25000]  # ridge penalties tried
RAPM_CV_FOLDS = 5          # cross-validation folds, split by game
RAPM_DECAY = {0: 1.0, 1: 0.5, 2: 0.25}  # weight of the current season, one back, two back (when processed)
RAPM_BOOTSTRAP = 100       # resamples of games for the uncertainty range on RAPM and LBV
LBV_INTERVAL = (10, 90)    # percentiles shown as the LBV range (an 80% interval)
REPLACEMENT_TOP_N = 9      # [TEAM decide] replacement level = players outside each team's top 9 by minutes
#: Context fits (high leverage, vs. starters, vs. bench) shrink toward the player's overall RAPM, so they can need much
#: larger penalties: a large lambda means the data can't tell the context apart from his overall number.
RAPM_CONTEXT_LAMBDAS = RAPM_LAMBDAS + [40000, 60000, 100000, 200000, 400000]
SPLIT_PRIOR_POSS_DEFAULT = 7000  # shrinkage constant k if the data gives no estimate (estimated per season; see metrics)
VERDICT_MIN_GAP = 1.5      # a verdict names a situation only if its shrunk net is 1.5+ per 100 above his overall
