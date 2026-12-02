"""Phase 1a: load one season's raw play-by-play and map it into the project's common event schema.

Raw formats differ by season (see docs/data_profile.md), so everything season-specific is handled here.
Later phases only ever see the common schema produced by :func:`normalize_events`.

Key decisions (each one is defended in docs/data_profile.md and docs/methodology.md):

* **Time attribution is backward.** ``play_length`` is the time since the previous event, and a row's lineup is the
  five-on-five that was on court during that time. So each row's own ``play_len_s`` is credited to its own lineup.
  Crediting time forward would give the stretch after a free throw to the pre-substitution lineup that the source
  keeps on free-throw rows.
* **Free-throw rows keep their own lineup.** In 2023-24 the source already gives free-throw rows the lineup at the time
  of the foul (CLAUDE.md quirk 9), so lineups are never forward-filled.
* **Rebounds carry a side and a dead-ball flag.** Team rebounds without a label get their side from the team of the
  last missed shot; rebounds after a missed non-final free throw are dead-ball rebounds and must never count as
  offensive rebounds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

AWAY_SLOTS = [f"a{i}" for i in range(1, 6)]
HOME_SLOTS = [f"h{i}" for i in range(1, 6)]
LINEUP_SLOTS = AWAY_SLOTS + HOME_SLOTS


# ----------------------------------------------------------------------------------------------- loading
def load_raw(season: str) -> pd.DataFrame:
    """Read one season's ``.csv.gz`` exactly as provided, every column as a string.

    Empty cells and the literal string ``"None"`` (seen in 2023-24 shot coordinates) become missing values.
    ``raw_row`` records the original file order, which is the final tie-breaker when sorting.
    """
    path = config.raw_path(season)
    if not path.exists():
        raise FileNotFoundError(f"Raw file for {season} not found at {path}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=["", "None"], compression="gzip")
    raw.insert(0, "raw_row", np.arange(len(raw), dtype=np.int64))
    return raw


# ----------------------------------------------------------------------------------------------- helpers
def hms_to_seconds(s: pd.Series) -> pd.Series:
    """Convert ``H:MM:SS`` strings (the raw time format) to integer seconds."""
    parts = s.str.split(":", expand=True).astype(int)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def period_start_seconds(period: pd.Series) -> pd.Series:
    """Game-clock seconds elapsed before a period starts (four 720 s quarters, then 300 s overtimes)."""
    p = period.astype(int)
    return config.PERIOD_SECONDS * np.minimum(p - 1, 4) + config.OT_SECONDS * np.maximum(p - 5, 0)


def game_length_seconds(max_period: pd.Series) -> pd.Series:
    """Total regulation + overtime length of a game, from its last period number."""
    return 4 * config.PERIOD_SECONDS + config.OT_SECONDS * np.maximum(max_period.astype(int) - 4, 0)


def split_player(player: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split the raw ``player`` field into (source_id, name).

    2025-26 stores ``"<id>/<name>"``; 2023-24 stores the name only. Returns a missing source_id where none exists.
    """
    has_id = player.str.match(r"^\d+/", na=False)
    source_id = player.where(has_id).str.split("/", n=1).str[0]
    name = player.where(~has_id, player.str.split("/", n=1).str[1])
    return source_id, name


def shot_zone(is_three: pd.Series, distance: pd.Series, x: pd.Series, y: pd.Series) -> pd.Series:
    """Classify a shot into five zones from distance (feet) and court coordinates (tenths of feet).

    rim: <= 4 ft (the restricted-area radius) · short_mid: 4-14 ft · long_mid: 2-pointers beyond 14 ft ·
    corner_3: a three with |x| >= 220 and y <= 92 (the straight sideline segment) · above_break_3: every other three.
    Raw files after 2023-24 may include ``area``; this function only needs distance and coordinates so it works for all.
    """
    corner = is_three & (x.abs() >= 220) & (y <= 92)
    zone = np.select(
        [corner, is_three, distance <= 4, distance <= 14, distance > 14],
        ["corner_3", "above_break_3", "rim", "short_mid", "long_mid"],
        default=None,
    )
    return pd.Series(zone, index=is_three.index, dtype="object")


# ----------------------------------------------------------------------------------------------- main step
def normalize_events(raw: pd.DataFrame, season: str) -> pd.DataFrame:
    """Map a raw season frame into the common event schema (names still raw; ids are added by ``identity``).

    Applies CLAUDE.md quirks 1-6 and the season-specific fixes recorded in docs/data_profile.md.
    """
    ev = pd.DataFrame({"season": season, "raw_row": raw["raw_row"]})

    # Quirk 1: game ids lose leading zeros; dates mix ISO and M/D/YYYY.
    ev["game_id"] = raw["game_id"].str.zfill(config.GAME_ID_WIDTH)
    ev["date"] = pd.to_datetime(raw["date"], format="mixed")
    # Quirk 2: phase comes from the game-id prefix, not the data_set label.
    prefix = ev["game_id"].str[:3]
    unknown = sorted(set(prefix) - set(config.PHASE_BY_PREFIX))
    if unknown:
        raise ValueError(f"{season}: unknown game-id prefixes {unknown}")
    ev["phase"] = prefix.map(config.PHASE_BY_PREFIX)
    ev["data_set"] = raw["data_set"]

    # Clock.
    ev["period"] = raw["period"].astype(int)
    ev["elapsed_s"] = hms_to_seconds(raw["elapsed"])
    ev["play_len_s"] = hms_to_seconds(raw["play_length"])
    ev["game_s"] = period_start_seconds(ev["period"]) + ev["elapsed_s"]
    ev["away_score"] = raw["away_score"].astype(int)
    ev["home_score"] = raw["home_score"].astype(int)

    # Event identity. Blank event types (2023-24: 2,790 rows, none of which score) are kept as "unknown".
    ev["event_type"] = raw["event_type"].fillna("unknown")
    ev["event_subtype"] = raw["type"]
    ev["team"] = raw["team"]
    ev["description"] = raw["description"]
    source_id, name = split_player(raw["player"])
    # Quirk 6: "undefined" = team technicals/ejections -> team event, no player.
    ev["team_event"] = name.eq("undefined") | (name.isna() & raw["team"].notna())
    ev["player_name"] = name.where(~name.eq("undefined"))
    ev["player_source_id"] = source_id
    for col in ["assist", "steal", "block", "entered", "left", "opponent"]:
        ev[f"{col}_name"] = raw[col]

    # Shots.
    is_shot = ev["event_type"].eq("shot")
    ev["shot_made"] = raw["result"].eq("made").where(is_shot)
    points = pd.to_numeric(raw["points"], errors="coerce")
    ev["points"] = points.fillna(0).astype(int)
    # Three-point attempts: the description's "3PT" tag (or 3 points scored) is more reliable than `type`.
    ev["is_three"] = is_shot & (raw["description"].str.contains("3PT", na=False) | points.eq(3))
    ev["shot_distance"] = pd.to_numeric(raw["shot_distance"], errors="coerce").where(is_shot)
    ev["shot_x"] = pd.to_numeric(raw["original_x"], errors="coerce").where(is_shot)
    ev["shot_y"] = pd.to_numeric(raw["original_y"], errors="coerce").where(is_shot)
    ev["shot_zone"] = shot_zone(ev["is_three"], ev["shot_distance"], ev["shot_x"], ev["shot_y"]).where(is_shot)

    # Free throws: which kind, and is it the last of a trip (only regular trips end possessions).
    is_ft = ev["event_type"].eq("free throw")
    ft_type = raw["type"].fillna("")
    ev["ft_made"] = raw["result"].eq("made").where(is_ft)
    ev["ft_num"] = pd.to_numeric(raw["num"], errors="coerce").where(is_ft).astype("Int8")
    ev["ft_of"] = pd.to_numeric(raw["outof"], errors="coerce").where(is_ft).astype("Int8")
    ev["ft_kind"] = pd.Series(
        np.select(
            [ft_type.str.contains("technical"), ft_type.str.contains("flagrant"), ft_type.str.contains("clear path")],
            ["technical", "flagrant", "clear_path"],
            default="regular",
        ),
        index=ev.index,
    ).where(is_ft)
    ev["ft_last_of_trip"] = (is_ft & ev["ft_kind"].eq("regular") & (ev["ft_num"] == ev["ft_of"])).fillna(False)

    # Lineups (names for now; identity.assign_ids converts them to player ids).
    for slot in LINEUP_SLOTS:
        ev[slot] = raw[slot]
    ev["lineup_ok"] = raw[LINEUP_SLOTS].notna().all(axis=1)

    # Quirk 5: stable sort by game, period, elapsed, then original row order.
    ev = ev.sort_values(["game_id", "period", "elapsed_s", "raw_row"], kind="mergesort").reset_index(drop=True)

    ev = _add_teams(ev, season)
    ev = _add_rebound_fields(ev)
    return ev


def _add_teams(ev: pd.DataFrame, season: str) -> pd.DataFrame:
    """Attach ``away_team`` / ``home_team`` per game.

    The raw file has no team columns for the two sides, so they come from shots and free throws: the shooter is
    always in his own side's lineup, and that row's ``team`` is his team.
    """
    s = ev[ev["event_type"].isin(["shot", "free throw"]) & ev["player_name"].notna()]
    in_away = s[AWAY_SLOTS].eq(s["player_name"], axis=0).any(axis=1)
    in_home = s[HOME_SLOTS].eq(s["player_name"], axis=0).any(axis=1)
    side = pd.Series(np.where(in_away, "away_team", np.where(in_home, "home_team", None)), index=s.index)
    s = s.assign(side=side).dropna(subset=["side"])
    counts = s.groupby(["game_id", "side"])["team"].nunique()
    if (counts > 1).any():
        raise ValueError(f"{season}: a side maps to more than one team in {counts[counts > 1].index.tolist()[:5]}")
    teams = s.groupby(["game_id", "side"])["team"].first().unstack()
    missing = set(ev["game_id"]) - set(teams.dropna().index)
    if missing:
        raise ValueError(f"{season}: could not identify both teams for games {sorted(missing)[:5]}")
    return ev.merge(teams, left_on="game_id", right_index=True, how="left")


def _add_rebound_fields(ev: pd.DataFrame) -> pd.DataFrame:
    """Add ``reb_side`` (offensive/defensive), ``reb_team_only`` and ``reb_dead_ball``.

    * Labeled rebounds keep their label ("rebound offensive" / "rebound defensive", or "offensive" / "defensive").
    * Unlabeled team rebounds are offensive if their team took the last missed shot/free throw, else defensive.
    * A rebound right after a missed non-final regular/flagrant free throw is a dead-ball rebound
      (the shooter gets another attempt), so it never counts as a real offensive rebound or ends a possession.
    """
    is_reb = ev["event_type"].eq("rebound")
    is_miss = (ev["event_type"].eq("shot") & ev["shot_made"].eq(False)) | (
        ev["event_type"].eq("free throw") & ev["ft_made"].eq(False) & ev["ft_kind"].ne("technical")
    )
    miss_team = ev["team"].where(is_miss)
    miss_nonfinal_ft = (
        ev["event_type"].eq("free throw") & (ev["ft_num"] < ev["ft_of"]).fillna(False)
    ).where(is_miss)
    g = ev["game_id"]
    last_miss_team = miss_team.groupby(g).ffill()
    last_miss_nonfinal = miss_nonfinal_ft.astype("boolean").groupby(g).ffill().fillna(False).astype(bool)

    sub = ev["event_subtype"].fillna("")
    labeled = np.select(
        [sub.str.contains("offensive"), sub.str.contains("defensive")], ["offensive", "defensive"], default=""
    )
    inferred = np.where(ev["team"].eq(last_miss_team), "offensive", "defensive")
    side = np.where(labeled != "", labeled, inferred)
    ev["reb_side"] = pd.Series(side, index=ev.index).where(is_reb)
    ev["reb_team_only"] = is_reb & ev["player_name"].isna()
    ev["reb_dead_ball"] = is_reb & last_miss_nonfinal
    return ev
