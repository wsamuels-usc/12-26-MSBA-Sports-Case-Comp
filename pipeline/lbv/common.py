"""Shared settings and helpers for the LBV build. Everything is relative to $BENCH_WORK (default /home/claude/work)."""
import os, pickle
import numpy as np, pandas as pd

WORK = os.environ.get("BENCH_WORK", "/home/claude/work")
DB = os.path.join(WORK, "out", "nba_pbp_2014_2026.db")
LBV = os.path.join(WORK, "lbv")
TMP = os.path.join(LBV, "tmp")      # intermediate pickles (possession tables, RAPM, slice sums)
OUT = os.path.join(LBV, "out")      # deliverables
os.makedirs(TMP, exist_ok=True); os.makedirs(OUT, exist_ok=True)

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2014, 2026)]   # 2014-15 .. 2025-26

# ---- bench eligibility (per player-team-season); parameters, not constants of nature
BENCH_PCT_MIN, MIN_GP, MIN_MPG = 0.50, 40, 15.0
MIN_MINUTES_OUTPUT = 100            # players with fewer minutes for a team are left out of the output tables
# ---- context
WP_TIME_OFFSET_MIN = 0.25           # minutes added under the square root so t = 0 stays finite (Will's design)
WP_TEST_SHARE = 0.20
GARBAGE_WP = 0.03                   # garbage time: 4th quarter / OT with WP < 3% or > 97%
HIGH_LEVERAGE_Q = 0.80              # high leverage = top 20% of the season's possessions
CLUTCH_SECONDS, CLUTCH_MARGIN = 300, 5
MID_MARGIN = 10                     # trailing / leading 10+ in Q1-Q3
# ---- RAPM
RAPM_LAMBDAS = [500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 25000]
RAPM_DECAY = {0: 1.0, 1: 0.5, 2: 0.25}
RAPM_CV_FOLDS = 5
REPLACEMENT_TOP_N = 9
INTERVAL_LEVEL = 0.80               # LBV range = posterior 10th-90th percentile
Z80 = 1.2815515655446004
# ---- situational shrinkage
K_MIN_POSS = 100                    # player-season-sides with >= this many possessions in the slice enter the k estimate
K_THRESHOLDS = (100, 50, 30)        # relax the 100-possession rule only when fewer than K_MIN_OBS player-season-sides qualify
K_MIN_OBS = 1000
R_FLOOR = 0.05                      # r <= this -> "no consistent difference" (k computed at r = R_FLOOR)
POOL_DECAY = {0: 1.0, 1: 0.5, 2: 0.25}

OFF = [f"o{i}" for i in range(1, 6)]
DEF = [f"d{i}" for i in range(1, 6)]


def wp_training_excluded(season, date):
    """WP training set leaves out the 2020 bubble restart (July 2020 on) and all of 2020-21. Model is still applied to them."""
    return season == "2020-21" or (season == "2019-20" and str(date)[:7] >= "2020-07")


def load(name):
    with open(os.path.join(TMP, name), "rb") as f:
        return pickle.load(f)


def save(obj, name):
    with open(os.path.join(TMP, name), "wb") as f:
        pickle.dump(obj, f, protocol=4)


def wp_design(margin, sec_left, home_sign):
    """WP features (offense's view): margin, margin/sqrt(t+.25), home*sqrt(t/48), 1/sqrt(t+.25), t/48; t = minutes left."""
    m = np.asarray(margin, float); t = np.clip(np.asarray(sec_left, float), 0, None) / 60; h = np.asarray(home_sign, float)
    inv = 1 / np.sqrt(t + WP_TIME_OFFSET_MIN)
    return np.column_stack([m, m * inv, h * np.sqrt(t / 48), inv, t / 48])
