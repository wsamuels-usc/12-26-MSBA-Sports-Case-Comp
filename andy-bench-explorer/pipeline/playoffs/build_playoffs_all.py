"""playoffs.json for every player-season (not only the 913 bench players behind the coach-trust finding).
A player's playoff team = the team he finished the regular season with (team_last), so players traded mid-season
are credited to their new team. rs = regular-season minutes per game played (all teams); po = playoff minutes per
playoff game his team played (DNPs count as 0); po = null means his final team missed the playoffs.
The coach-trust summary ('ev') is kept from the original bench-only analysis (analyst/idea_playoffs.py)."""
import os, json, pandas as pd
W = os.environ.get("BENCH_WORK", "/home/claude/work")
OLD = json.load(open(f"{W}/staging2/playoffs.json"))
SEAS = json.load(open(f"{W}/staging2/lbv.json"))["seasons"]
P = pd.read_pickle(f"{W}/analyst/cache/ps.pkl")
PO = pd.concat([pd.read_pickle(f"{W}/analyst/cache/po_pg_{s}.pkl") for s in SEAS])
PG = pd.concat([pd.read_pickle(f"{W}/analyst/cache/po_games_{s}.pkl") for s in SEAS])
tg = pd.concat([PG[["season", "game_id", "ht"]].rename(columns={"ht": "team"}), PG[["season", "game_id", "at"]].rename(columns={"at": "team"})])
team_games = tg.groupby(["season", "team"]).game_id.nunique()
po_min = PO.groupby(["season", "player", "team"]).dur.sum() / 60
# playoff team = the team he actually played playoff minutes for; otherwise the team of his last regular-season game
po_team = po_min.reset_index().sort_values("dur").drop_duplicates(["season", "player"], keep="last").set_index(["season", "player"]).team
import pickle
last_team = {}
for si, S in enumerate(SEAS):
    d = pickle.load(open(f"{W}/seasons/{S[:4]}.pkl", "rb")); seg = d["seg"]; date = d["games"].date
    seg = seg[seg.game_id.str.startswith("002")]
    for side, tcol in (("h", "ht"), ("a", "at")):
        for i in range(1, 6):
            x = pd.DataFrame({"player": seg[f"{side}{i}"].values, "team": seg[tcol].values, "date": seg.game_id.map(date).values, "gid": seg.game_id.values})
            for r in x.sort_values(["date", "gid"]).drop_duplicates("player", keep="last").itertuples():
                k = (S, r.player)
                if k not in last_team or (r.date, r.gid) > last_team[k][0]: last_team[k] = ((r.date, r.gid), r.team)
rows = []
for r in P.itertuples():
    si = SEAS.index(r.season); rs = round(r.min_all / r.games, 1) if r.games else None
    tm = po_team.get((r.season, r.player)) or last_team.get((r.season, r.player), (None, r.team_last))[1]
    tg_ = team_games.get((r.season, tm))
    if tg_ is None: rows.append([r.player, si, tm, rs, None]); continue
    m = po_min.get((r.season, r.player, tm), 0.0)
    rows.append([r.player, si, tm, rs, round(m / tg_, 1)])
# consistency check against the original 913 rows
new = {(a[0], a[1]): a for a in rows}
diff = [(o, new.get((o[0], o[1]))) for o in OLD["rows"] if new.get((o[0], o[1])) is None or abs((new[(o[0], o[1])][4] or 0) - o[4]) > 0.11 or new[(o[0], o[1])][2] != o[2]]
print("players:", len(rows), "made playoffs:", sum(a[4] is not None for a in rows), "| original rows that differ:", len(diff), diff[:5])
json.dump({"cols": OLD["cols"], "rows": rows, "ev": OLD["ev"],
           "src": "every player-season; team = team he finished the regular season with; po = playoff min per team playoff game (DNP = 0); po null = team missed the playoffs. ev from the bench-only analysis."},
          open(f"{W}/staging2/playoffs.json", "w"), separators=(",", ":"))
