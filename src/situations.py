"""Phase 3b: tag every possession with its game context (SPEC 3 Phase 3, 6.1, 6.2).

Output: ``possession_context.parquet``, one row per possession (joins to ``possessions.parquet`` on ``poss_id``):

* ``wp_off``, ``leverage`` (``src/wp_model.py``), ``garbage``, ``clutch``, ``high_lev``, ``bench_stretch``:
  the same for both teams.
* Team-specific flags, once for the offense (``off_*``) and once for the defense (``def_*``): margin, clutch leading/tied,
  clutch trailing, trailing/leading 10+ mid-game, after an opponent run, home, back-to-back.
* The opponent/lineup buckets of SPEC 6.2 are tagged in the filter table from ``off_starters`` / ``def_starters``
  and the opponent defense tiers (``src/filter_table.py``); "strong / weak defenders" needs RAPM (Phase 4).

``SITUATIONS`` lists the game-situation filter options. They overlap (a home possession can also be clutch), so the
filter table stores each one as its own slice and the app never adds slices together (SPEC 6.0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.wp_model import WPModel, tag_wp

#: Game-situation filter options (SPEC 6.1): key -> label. Every option except "all_garbage" excludes garbage time.
SITUATIONS: dict[str, str] = {
    "all": "All (garbage time excluded)",
    "all_garbage": "All, including garbage time",
    "clutch_lead": "Clutch: leading or tied",
    "clutch_trail": "Clutch: trailing",
    "high_lev": "High leverage (top 20%)",
    "bench_stretch": "Bench-unit stretch (first 6:00 of Q2 and Q4)",
    "trail10_mid": "Trailing 10+ mid-game (Q2-Q3)",
    "lead10_mid": "Leading 10+ mid-game (Q2-Q3)",
    "after_run": "After an opponent run (8+ unanswered)",
    "home": "Home",
    "away": "Away",
    "b2b": "Back-to-back (2nd game)",
}
TEAM_FLAGS = ["clutch_lead", "clutch_trail", "trail10_mid", "lead10_mid", "after_run", "home", "b2b"]


def _after_run(poss: pd.DataFrame) -> np.ndarray:
    """For each possession, the team that has just been on the wrong end of a run (None if no such window).

    A run = consecutive points by one team with none by the other (across periods, within a game). When a run first
    reaches ``RUN_POINTS``, the next ``RUN_WINDOW`` possessions of the game are tagged for the team that was run on.
    Points scored by the defense in a possession (technical free throws) count before the offense's points.
    """
    out = np.full(len(poss), None, dtype=object)
    p = poss[["game_id", "offense", "defense", "off_pts", "def_pts"]].to_numpy()
    game = None
    for i, (g, off, dfn, opts, dpts) in enumerate(p):
        if g != game:
            game, run_team, run_pts, crossed, window_team, left = g, None, 0, False, None, 0
        if left > 0:
            out[i] = window_team
            left -= 1
        for team, other, pts in ((dfn, off, dpts), (off, dfn, opts)):
            if pts <= 0:
                continue
            if team == run_team:
                run_pts += pts
            else:
                run_team, run_pts, crossed = team, pts, False
            if run_pts >= config.RUN_POINTS and not crossed:
                crossed, window_team, left = True, other, config.RUN_WINDOW
    return out


def _back_to_back(poss: pd.DataFrame) -> set[tuple[str, pd.Timestamp]]:
    """(team, date) pairs where the team also played the day before (all game phases count)."""
    td = pd.concat([poss[["away_team", "date"]].set_axis(["team", "date"], axis=1),
                    poss[["home_team", "date"]].set_axis(["team", "date"], axis=1)]).drop_duplicates()
    played = set(zip(td["team"], td["date"]))
    return {(t, d) for t, d in played if (t, d - pd.Timedelta(days=1)) in played}


def tag_context(poss: pd.DataFrame, model: WPModel) -> pd.DataFrame:
    """Build the possession context table (see module docstring). ``poss`` must be sorted by game and possession."""
    poss = poss.sort_values("poss_id")
    c = tag_wp(poss, model)
    period = poss["period"].to_numpy()
    late = (period >= 4) & (poss["sec_left_period"].to_numpy() <= config.CLUTCH_SECONDS)
    margin = poss["margin_start"].to_numpy()
    c["garbage"] = (period >= 4) & ((c["wp_off"] < config.GARBAGE_WP) | (c["wp_off"] > 1 - config.GARBAGE_WP)).to_numpy()
    c["clutch"] = late & (np.abs(margin) <= config.CLUTCH_MARGIN)
    rs = (poss["phase"] == "regular").to_numpy()
    c["high_lev"] = c["leverage"].to_numpy() >= np.quantile(c["leverage"].to_numpy()[rs], config.HIGH_LEVERAGE_Q)
    c["bench_stretch"] = np.isin(period, [2, 4]) & (
        poss["sec_left_period"].to_numpy() > config.PERIOD_SECONDS - config.BENCH_STRETCH_SECONDS)

    run_on = _after_run(poss)
    b2b = _back_to_back(poss)
    mid = np.isin(period, [2, 3])
    for side, team_col, sign in [("off", "offense", 1), ("def", "defense", -1)]:
        m = sign * margin
        team = poss[team_col].to_numpy()
        c[f"{side}_margin"] = m
        c[f"{side}_clutch_lead"] = c["clutch"].to_numpy() & (m >= 0)
        c[f"{side}_clutch_trail"] = c["clutch"].to_numpy() & (m < 0)
        c[f"{side}_trail10_mid"] = mid & (m <= -config.MIDGAME_MARGIN)
        c[f"{side}_lead10_mid"] = mid & (m >= config.MIDGAME_MARGIN)
        c[f"{side}_after_run"] = run_on == team
        c[f"{side}_home"] = team == poss["home_team"].to_numpy()
        c[f"{side}_b2b"] = np.array([(t, d) in b2b for t, d in zip(team, poss["date"])], dtype=bool)
    # Compact types: this table is committed for every season.
    c = c.astype({"wp_off": np.float32, "leverage": np.float32, "off_margin": np.int16, "def_margin": np.int16})
    return c


def situation_masks(ctx: pd.DataFrame, side: str) -> dict[str, np.ndarray]:
    """Boolean mask per game-situation option for rows of ``ctx`` (possession context, possibly repeated per row),
    from the point of view of the offense (``side='off'``) or the defense (``side='def'``)."""
    ok = ~ctx["garbage"].to_numpy()
    masks = {"all": ok, "all_garbage": np.ones(len(ctx), dtype=bool),
             "high_lev": ok & ctx["high_lev"].to_numpy(), "bench_stretch": ok & ctx["bench_stretch"].to_numpy()}
    for f in TEAM_FLAGS:
        masks[f] = ok & ctx[f"{side}_{f}"].to_numpy()
    masks["away"] = ok & ~ctx[f"{side}_home"].to_numpy()
    return {k: masks[k] for k in SITUATIONS}
