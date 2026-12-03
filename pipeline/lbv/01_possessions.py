"""Step 1. Raw play-by-play (SQLite) -> one possession table + player-game table per regular season.

Usage: python3 01_possessions.py [season ...]      (default: all seasons)
Writes tmp/poss_<season>.pkl = {"poss": DataFrame, "pg": DataFrame, "games": DataFrame, "checks": dict}

Possession rules (Will's CLAUDE.md / src/possessions.py): a possession ends on a made field goal (unless an and-1 free
throw follows; then the free throw ends it), a turnover, the made last free throw of a regular trip (technical,
flagrant and clear-path free throws never end one), a real defensive rebound (rebounds after a missed non-final free
throw are dead-ball and ignored), or the end of a period. Every event row belongs to exactly one possession, so
possession points add up to the final score. The possession's 10 players = the lineup on its last row (free-throw rows
carry their own lineup; we never forward-fill across them). Game state (margin, time left) is taken at the START.
"""
import sys, sqlite3, time
import numpy as np, pandas as pd
from common import *

A = [f"a{i}" for i in range(1, 6)]; H = [f"h{i}" for i in range(1, 6)]; L = A + H
COLS = ["game_id", "date", "period", "away_score", "home_score", "elapsed", "team", "event_type", "type", "player",
        "points", "result", "num", "outof", "description", "home_team", "away_team", "team_possession"] + L


def hms(s):
    p = s.str.split(":", expand=True).astype(float)
    return p[0] * 3600 + p[1] * 60 + p[2]


def load_events(season):
    """Regular-season rows (game_id prefix 002) in stable game/period/clock order, with normalized fields."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    ev = pd.read_sql(f"select rowid as rid, {','.join(COLS)} from pbp where season=? order by rowid", con, params=[season])
    con.close()
    ev["game_id"] = ev["game_id"].str.zfill(10)
    ev = ev[ev.game_id.str.startswith("002")].copy()
    ev["date"] = pd.to_datetime(ev["date"], format="mixed").dt.strftime("%Y-%m-%d")
    ev["period"] = ev["period"].astype(int)
    ev["el"] = hms(ev["elapsed"])
    ev = ev.sort_values(["game_id", "period", "el", "rid"], kind="mergesort").reset_index(drop=True)
    ev["game_s"] = np.where(ev.period <= 4, (ev.period - 1) * 720, 2880 + (ev.period - 5) * 300) + ev.el
    ev["event_type"] = ev["event_type"].fillna("unknown")
    ev["player"] = ev["player"].str.split("/", n=1).str[-1]
    ev.loc[ev.player == "undefined", "player"] = None        # team technicals / ejections are team events
    ev["points"] = pd.to_numeric(ev["points"], errors="coerce").fillna(0).astype(int)
    ev["lineup_ok"] = ev[L].notna().all(axis=1)
    # home / away team per game: newer files carry them; older ones are inferred from the shooter's side of the lineup
    if ev["home_team"].notna().any():
        ht = ev.groupby("game_id")["home_team"].first(); at = ev.groupby("game_id")["away_team"].first()
    else:
        s = ev[ev.event_type.isin(["shot", "free throw"]) & ev.player.notna() & ev.lineup_ok]
        in_home = s[H].eq(s["player"], axis=0).any(axis=1); in_away = s[A].eq(s["player"], axis=0).any(axis=1)
        ht = s[in_home].groupby("game_id")["team"].agg(lambda x: x.mode()[0])
        at = s[in_away].groupby("game_id")["team"].agg(lambda x: x.mode()[0])
    ev["ht"] = ev.game_id.map(ht); ev["at"] = ev.game_id.map(at)
    # free throws
    is_ft = ev.event_type.eq("free throw")
    txt = (ev["type"].fillna("") + " " + ev["description"].fillna("")).str.lower()
    kind = np.select([txt.str.contains("technical"), txt.str.contains("flagrant"), txt.str.contains("clear path")],
                     ["technical", "flagrant", "clear_path"], "regular")
    ev["ft_kind"] = pd.Series(kind, index=ev.index).where(is_ft)
    ev["made"] = ev["result"].eq("made")
    ev["ft_last"] = is_ft & ev.ft_kind.eq("regular") & (ev.num == ev.outof)
    # rebounds: side (labelled, or inferred for unlabeled team rebounds) and dead-ball flag
    is_reb = ev.event_type.eq("rebound")
    is_miss = (ev.event_type.eq("shot") & ~ev.made) | (is_ft & ~ev.made & ev.ft_kind.ne("technical"))
    g = ev.game_id
    last_miss_team = ev.team.where(is_miss).groupby(g).ffill()
    nonfinal = (is_ft & (ev.num < ev.outof)).where(is_miss).astype("boolean").groupby(g).ffill().fillna(False).astype(bool)
    sub = ev["type"].fillna("")
    side = np.where(sub.str.contains("offensive"), "offensive", np.where(sub.str.contains("defensive"), "defensive",
                    np.where(ev.team.eq(last_miss_team), "offensive", "defensive")))
    ev["reb_side"] = pd.Series(side, index=ev.index).where(is_reb)
    ev["reb_dead"] = is_reb & nonfinal
    return ev


def tag_possessions(ev):
    """Add poss_id and offense (team with the ball) to every row. Port of Will's tag_possessions."""
    other = np.where(ev.team.eq(ev["at"]), ev["ht"], ev["at"])
    et = ev.event_type
    ft1 = ev[(et == "free throw") & (ev.ft_kind == "regular") & (ev.outof == 1)]
    keys = set(zip(ft1.game_id, ft1.game_s, ft1.team))
    made_fg = (et == "shot") & ev.made
    and1 = made_fg & pd.Series([k in keys for k in zip(ev.game_id, ev.game_s, ev.team)], index=ev.index)
    made_fg_end = made_fg & ~and1
    tov_end = (et == "turnover") & ev.team.notna()
    ft_end = ev.ft_last & ev.made
    dreb_end = (et == "rebound") & ev.reb_side.eq("defensive") & ~ev.reb_dead & ev.team.notna()
    period_end = (et == "end of period") | ev.game_id.ne(ev.game_id.shift(-1)) | ev.period.ne(ev.period.shift(-1))
    ends = made_fg_end | tov_end | ft_end | dreb_end | period_end
    end_off = pd.Series(np.select([made_fg_end | tov_end | ft_end, dreb_end], [ev.team, other], default=None), index=ev.index, dtype=object)
    seg = (ends.cumsum() - ends).astype(np.int64)
    off_action = (et == "shot") | ((et == "free throw") & ev.ft_kind.ne("technical")) | (et == "turnover") \
        | ((et == "rebound") & ev.reb_side.eq("offensive") & ~ev.reb_dead)
    last_action_team = ev.team.where(off_action).groupby(seg).last()
    all_segs = pd.Index(np.unique(seg.values))
    seg_off = end_off[ends & end_off.notna()].groupby(seg[ends & end_off.notna()]).first().reindex(all_segs)
    seg_off = seg_off.where(seg_off.notna(), last_action_team.reindex(all_segs))
    # segments with no offensive action (e.g. a technical FT before the buzzer) join the previous possession in the game
    seg_game = ev.groupby(seg)["game_id"].first()
    target = pd.Series(np.where(seg_off.notna(), seg_off.index, np.nan), index=seg_off.index)
    target = target.groupby(seg_game).ffill().groupby(seg_game).bfill().astype(np.int64)
    ev["poss_id"] = seg.map(target).values
    ev["offense"] = ev["poss_id"].map(seg_off).values
    return ev


def build(season):
    t0 = time.time()
    ev = tag_possessions(load_events(season))
    ev["defense"] = np.where(ev.offense.eq(ev["at"]), ev["ht"], ev["at"])
    ev["off_pts"] = ev.points.where(ev.team.eq(ev.offense), 0); ev["def_pts"] = ev.points.where(ev.team.eq(ev.defense), 0)
    # lineups: rows with a null slot are zero-duration in-between states -> take the last complete lineup
    ev[L] = ev[L].where(ev.lineup_ok).groupby([ev.game_id, ev.period]).ffill().groupby([ev.game_id, ev.period]).bfill()
    gp = ev.groupby("poss_id", sort=True)
    last, first = gp.tail(1).set_index("poss_id"), gp.head(1).set_index("poss_id")
    p = pd.DataFrame({"season": season, "game_id": last.game_id, "date": last.date, "period": last.period,
                      "offense": last.offense, "defense": last.defense, "ht": last["ht"], "at": last["at"]})
    p["off_home"] = p.offense.eq(p["ht"])
    oh = p.off_home.values[:, None]
    p[OFF] = np.where(oh, last[H].values, last[A].values); p[DEF] = np.where(oh, last[A].values, last[H].values)
    p["end_s"] = last.game_s
    pstart = np.where(p.period <= 4, (p.period - 1) * 720, 2880 + (p.period - 5) * 300)
    p["start_s"] = np.maximum(p.groupby("game_id")["end_s"].shift(1).fillna(0).values, pstart)
    a0 = first.away_score - np.where(first.team.eq(first["at"]), first.points, 0)
    h0 = first.home_score - np.where(first.team.eq(first["ht"]), first.points, 0)
    p["margin_start"] = np.where(p.off_home, h0 - a0, a0 - h0)             # offense minus defense
    p["sec_left"] = np.where(p.period <= 4, 2880 - p.start_s, 300 - (p.start_s - pstart))   # in OT: left in that OT
    p["off_pts"] = gp["off_pts"].sum(); p["def_pts"] = gp["def_pts"].sum()
    p = p.reset_index(drop=True)

    # ---- player-games: seconds on court (time since the previous event goes to this row's lineup) and starter flag
    ev["dur"] = (ev.el - ev.groupby(["game_id", "period"])["el"].shift(1).fillna(0)).clip(lower=0)
    parts = []
    for cols, tcol in ((H, "ht"), (A, "at")):
        for c in cols:
            parts.append(pd.DataFrame({"game_id": ev.game_id.values, "team": ev[tcol].values, "player": ev[c].values, "sec": ev.dur.values}))
    pg = pd.concat(parts).groupby(["game_id", "team", "player"], as_index=False)["sec"].sum()
    st = ev[ev.period == 1].groupby("game_id").head(1)
    starters = set()
    for cols, tcol in ((H, "ht"), (A, "at")):
        for c in cols:
            starters |= set(zip(st.game_id, st[tcol], st[c]))
    pg["started"] = [k in starters for k in zip(pg.game_id, pg.team, pg.player)]

    games = ev.groupby("game_id").agg(date=("date", "first"), ht=("ht", "first"), at=("at", "first"),
                                      hs=("home_score", "max"), as_=("away_score", "max"), nper=("period", "max"))
    # ---- validation
    et = ev.event_type
    f = pd.DataFrame({"game_id": ev.game_id, "team": ev.team, "fga": et.eq("shot"), "fta": et.eq("free throw") & ev.ft_kind.ne("technical"),
                      "oreb": et.eq("rebound") & ev.reb_side.eq("offensive") & ~ev.reb_dead & ev.player.notna(),
                      "toreb": et.eq("rebound") & ev.reb_side.eq("offensive") & ~ev.reb_dead & ev.player.isna(),
                      "tov": et.eq("turnover")}).dropna(subset=["team"]).groupby(["game_id", "team"]).sum()
    f["formula"] = f.fga + 0.44 * f.fta - f.oreb + f.tov; f["formula2"] = f.formula - f.toreb
    cnt = p.groupby(["game_id", "offense"]).size().rename("n"); cnt.index.names = ["game_id", "team"]
    f = f.join(cnt)
    tm = pg.groupby(["game_id", "team"])["sec"].sum() / 60
    exp_min = (240 + 25 * (games.nper - 4).clip(lower=0)).reindex(tm.index.get_level_values(0)).values
    pts = p.groupby("game_id")[["off_pts", "def_pts"]].sum().sum(axis=1)
    reg_ot = 48 + 5 * (games.nper - 4).clip(lower=0)
    per48 = (f["n"] / reg_ot.reindex(f.index.get_level_values(0)).values * 48)
    checks = {"season": season, "games": int(len(games)), "possessions": int(len(p)),
              "poss_per_team_game_mean": round(float(f.n.mean()), 2), "poss_p1": float(f.n.quantile(.01)), "poss_p99": float(f.n.quantile(.99)),
              "poss_per48_mean": round(float(per48.mean()), 2),
              "formula_mean": round(float(f.formula.mean()), 2), "formula_all_oreb_mean": round(float(f.formula2.mean()), 2),
              "r_count_vs_formula": round(float(np.corrcoef(f.n, f.formula)[0, 1]), 3),
              "r_count_vs_formula_all_oreb": round(float(np.corrcoef(f.n, f.formula2)[0, 1]), 3),
              "games_points_match_final": int((pts == games.hs + games.as_).sum()),
              "team_games_minutes_off_by_gt_0.1": int((np.abs(tm.values - exp_min) > 0.1).sum()),
              "ppp": round(float(p.off_pts.mean()), 4), "starters_per_team_game_ok": float((pg.groupby(["game_id", "team"]).started.sum() == 5).mean()),
              "secs": round(time.time() - t0)}
    if ev["team_possession"].notna().any():   # 2025-26 only: compare with the source's own possession column
        tp = ev.team_possession.groupby(ev.game_id).ffill()
        new = tp.notna() & ((tp != tp.groupby(ev.game_id).shift()) | (ev.period != ev.groupby("game_id").period.shift()))
        src = new.groupby([ev.game_id, tp]).sum(); src.index.names = ["game_id", "team"]
        j = f.join(src.rename("src")).dropna()
        checks["source_team_possession_mean"] = round(float(j.src.mean()), 2); checks["r_count_vs_source"] = round(float(np.corrcoef(j.n, j.src)[0, 1]), 3)
    for c in ["game_id", "date", "offense", "defense", "ht", "at", "season"] + OFF + DEF:
        p[c] = p[c].astype("category")
    save({"poss": p, "pg": pg, "games": games, "checks": checks}, f"poss_{season}.pkl")
    print(checks, flush=True)


if __name__ == "__main__":
    for s in (sys.argv[1:] or SEASONS):
        build(s)
