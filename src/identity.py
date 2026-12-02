"""Phase 1b: give every player a stable ``player_id`` (SPEC 6.7).

Some raw files carry real NBA ids (2025-26: ``"<id>/<name>"``); others carry names only (2023-24). Rules:

1. **Alias table first.** ``src/player_aliases.csv`` maps known name variants (renames, Jr./II suffix changes) to one
   canonical name. It is hand-maintained and committed, so every merge is visible and reviewable.
2. **Real ids win.** In a season with ids, a player's id comes from the file. In a season without ids, a canonical
   name that appears in ``real_id_registry.csv`` (built from every processed season that has ids) gets that real id,
   unless the registry has two different ids for the name (then it is reported and not linked).
3. **Name-based ids** otherwise: ``N:<normalized name>``. The ``N:`` prefix means it can never equal a numeric real id.
4. **Same name, two players:** a name on the floor for two teams on the same date, or on both sides of one game,
   is split by team (``N:<name>|<TEAM>``).
5. Everything above is written to ``identity_report.csv`` for a human to review.

Team membership is read from lineups: the ``a1..a5`` slots belong to the away team and ``h1..h5`` to the home team, so
every name occurrence has a known team without relying on the event's ``team`` column.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from src import config
from src.clean import AWAY_SLOTS, HOME_SLOTS, LINEUP_SLOTS

REGISTRY_FILE = config.PROCESSED_DIR / "real_id_registry.csv"
SUFFIX_RE = re.compile(r"\s+(jr|sr|ii|iii|iv|v)$")

#: Event columns holding a name, and whether that player is on the acting team (True) or the other team (False).
EVENT_NAME_COLUMNS = {
    "player_name": True, "assist_name": True, "entered_name": True, "left_name": True,
    "steal_name": False, "block_name": False, "opponent_name": False,
}


def normalize_name(name: str) -> str:
    """Matching key for a name: accents stripped, lower case, no punctuation, single spaces. Suffixes are kept,
    because "Gary Payton" and "Gary Payton II" are different people; suffix variants are merged only via the alias table."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.,'’\-]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def load_aliases(season: str) -> dict[str, str]:
    """Alias -> canonical name for one season (rows with a blank ``seasons`` column apply to every season)."""
    if not config.ALIAS_FILE.exists():
        return {}
    a = pd.read_csv(config.ALIAS_FILE, dtype=str, keep_default_na=False)
    applies = a["seasons"].eq("") | a["seasons"].str.split(";").apply(lambda xs: season in xs)
    return dict(zip(a.loc[applies, "alias"], a.loc[applies, "canonical"]))


def name_occurrences(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, raw name, team) seen in any lineup slot, with the game date."""
    parts = []
    for slots, team_col in [(AWAY_SLOTS, "away_team"), (HOME_SLOTS, "home_team")]:
        sub = ev[["game_id", "date", team_col] + slots].drop_duplicates()
        long = sub.melt(id_vars=["game_id", "date", team_col], value_vars=slots, value_name="raw_name")
        parts.append(long.rename(columns={team_col: "team"})[["game_id", "date", "raw_name", "team"]])
    occ = pd.concat(parts).dropna(subset=["raw_name"]).drop_duplicates()
    return occ.reset_index(drop=True)


def _event_only_occurrences(ev: pd.DataFrame, occ: pd.DataFrame) -> pd.DataFrame:
    """Names that appear in event columns of a game but never in that game's lineups (e.g. a technical from the bench).
    Their team comes from the event's team column (or the other team, for steals/blocks/fouled players)."""
    seen = set(zip(occ["game_id"], occ["raw_name"]))
    rows = []
    for col, same_team in EVENT_NAME_COLUMNS.items():
        e = ev[ev[col].notna() & ev["team"].notna()][["game_id", "date", col, "team", "away_team", "home_team"]]
        if not same_team:
            e = e.assign(team=np.where(e["team"].eq(e["away_team"]), e["home_team"], e["away_team"]))
        e = e.rename(columns={col: "raw_name"})[["game_id", "date", "raw_name", "team"]]
        mask = [k not in seen for k in zip(e["game_id"], e["raw_name"])]
        rows.append(e[mask])
    return pd.concat(rows).drop_duplicates()


def build_players(ev: pd.DataFrame, season: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Decide a player_id for every (game, raw name) in one season.

    Returns ``(game_map, players, report)``:
      * game_map: game_id, raw_name, team, player_id — the lookup used to label every name column.
      * players: one row per player_id with display name, raw names, teams and where the id came from.
      * report: rows for identity_report.csv.
    """
    occ = name_occurrences(ev)
    extra = _event_only_occurrences(ev, occ)
    occ = pd.concat([occ.assign(on_court=True), extra.assign(on_court=False)], ignore_index=True)

    aliases = load_aliases(season)
    occ["canonical"] = occ["raw_name"].map(lambda n: aliases.get(n, n))
    occ["key"] = occ["canonical"].map(normalize_name)
    report: list[dict] = []

    # Rule 4: same name on two teams on one date (or both sides of a game) = two different players.
    per_day = occ.groupby(["key", "date"])["team"].nunique()
    split_keys = set(per_day[per_day > 1].index.get_level_values("key"))
    for k in sorted(split_keys):
        teams = sorted(occ.loc[occ["key"].eq(k), "team"].unique())
        report.append(dict(kind="same_name_split", name=k, detail=f"split by team: {', '.join(teams)}"))

    # Rule 2: real ids from this season's file, or from the registry of seasons that have ids.
    real = _real_ids_this_season(ev)
    registry = _load_registry()
    def pick_id(key: str, team: str) -> tuple[str, str]:
        if key in real:
            return real[key], "file"
        hits = registry.get(key, [])
        if len(hits) == 1:
            return hits[0], "registry"
        base = f"N:{key}"
        return (f"{base}|{team}" if key in split_keys else base), ("name_ambiguous_registry" if hits else "name")

    picked = occ.apply(lambda r: pick_id(r["key"], r["team"]), axis=1, result_type="expand")
    occ["player_id"], occ["id_source"] = picked[0], picked[1]

    # Players table.
    occ = occ.sort_values("date")
    players = occ.groupby("player_id").agg(
        display_name=("canonical", "last"),
        raw_names=("raw_name", lambda s: "; ".join(sorted(set(s)))),
        teams=("team", lambda s: ";".join(dict.fromkeys(s))),
        id_source=("id_source", "first"),
    ).reset_index()
    players.insert(0, "season", season)

    # Report: aliases applied, suffix/punctuation near-misses, team changes, unmatched / ambiguous names.
    for raw_name, canon in sorted(set(zip(occ["raw_name"], occ["canonical"]))):
        if raw_name != canon:
            report.append(dict(kind="alias_applied", name=raw_name, detail=f"-> {canon}"))
    stripped = players.assign(base=players["display_name"].map(lambda n: SUFFIX_RE.sub("", normalize_name(n))))
    for base, grp in stripped.groupby("base"):
        if grp["player_id"].nunique() > 1:
            report.append(dict(kind="suffix_candidate", name=base,
                               detail="different ids differ only by a suffix: " + " | ".join(grp["display_name"])))
    for _, p in players.iterrows():
        if ";" in p["teams"]:
            report.append(dict(kind="team_change", name=p["display_name"], player_id=p["player_id"], detail=p["teams"]))
        if p["id_source"].startswith("name"):
            kind = "ambiguous_real_id" if p["id_source"] == "name_ambiguous_registry" else "no_real_id"
            report.append(dict(kind=kind, name=p["display_name"], player_id=p["player_id"], detail=p["raw_names"]))
    for _, r in occ[~occ["on_court"]].drop_duplicates(["raw_name", "team"]).iterrows():
        report.append(dict(kind="event_name_not_on_court", name=r["raw_name"], player_id=r["player_id"],
                           detail=f"{r['team']} first seen {r['game_id']}"))
    rep = pd.DataFrame(report, columns=["kind", "name", "player_id", "detail"])
    rep.insert(0, "season", season)

    game_map = occ[["game_id", "raw_name", "team", "player_id"]].drop_duplicates(["game_id", "raw_name", "team"])
    return game_map, players, rep


def _real_ids_this_season(ev: pd.DataFrame) -> dict[str, str]:
    """Normalized name -> real id from this season's ``player`` field (empty for name-only seasons).
    Raises if one name carries two ids in a season; that case must be handled by team before going further."""
    s = ev[ev["player_source_id"].notna()][["player_name", "player_source_id"]].drop_duplicates()
    if s.empty:
        return {}
    s = s.assign(key=s["player_name"].map(normalize_name))
    dup = s.groupby("key")["player_source_id"].nunique()
    if (dup > 1).any():
        raise ValueError(f"Same name with two real ids in one season: {dup[dup > 1].index.tolist()}")
    return dict(zip(s["key"], s["player_source_id"]))


def _load_registry() -> dict[str, list[str]]:
    """Normalized name -> list of distinct real ids seen across processed seasons that have ids."""
    if not REGISTRY_FILE.exists():
        return {}
    r = pd.read_csv(REGISTRY_FILE, dtype=str)
    return r.groupby("key")["real_id"].apply(lambda s: sorted(set(s))).to_dict()


def update_registry(players: pd.DataFrame) -> None:
    """Add this season's file-sourced real ids to the cross-season registry (no-op for name-only seasons)."""
    real = players[players["id_source"].eq("file")]
    if real.empty:
        return
    new = pd.DataFrame({"key": real["display_name"].map(normalize_name), "real_id": real["player_id"],
                        "display_name": real["display_name"], "season": real["season"]})
    if REGISTRY_FILE.exists():
        old = pd.read_csv(REGISTRY_FILE, dtype=str)
        new = pd.concat([old[old["season"] != real["season"].iloc[0]], new])
    new.sort_values(["key", "season"]).to_csv(REGISTRY_FILE, index=False)


def assign_ids(ev: pd.DataFrame, game_map: pd.DataFrame) -> pd.DataFrame:
    """Replace lineup names with player ids and add an ``*_id`` column for every event name column.

    Lookups are by (game, name, team), so a name split by team (rule 4) resolves to the right player. Event columns
    fall back to (game, name) when the row's team column is unreliable (e.g. jump balls), as long as that name
    belongs to only one player in the game.
    """
    lut = {(g, n, t): pid for g, n, t, pid in game_map.itertuples(index=False)}
    per_game = game_map.groupby(["game_id", "raw_name"])["player_id"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else None)
    lut_game = per_game.dropna().to_dict()

    out = ev.copy()
    for slots, team_col in [(AWAY_SLOTS, "away_team"), (HOME_SLOTS, "home_team")]:
        for slot in slots:
            keys = zip(out["game_id"], out[slot], out[team_col])
            out[slot] = [lut.get(k) if isinstance(k[1], str) else None for k in keys]
    other = np.where(out["team"].eq(out["away_team"]), out["home_team"], out["away_team"])
    for col, same_team in EVENT_NAME_COLUMNS.items():
        team = out["team"] if same_team else pd.Series(other, index=out.index)
        keys = zip(out["game_id"], out[col], team)
        out[col.replace("_name", "_id")] = [
            (lut.get(k) or lut_game.get((k[0], k[1]))) if isinstance(k[1], str) else None for k in keys
        ]
    rename = {f"a{i}": f"away_{i}" for i in range(1, 6)} | {f"h{i}": f"home_{i}" for i in range(1, 6)}
    return out.rename(columns=rename)
