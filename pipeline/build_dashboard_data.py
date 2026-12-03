"""Rebuild the Bench explorer's extra data files: playoffs.json, teams.json, compare.json.

Usage:  BENCH_WORK=/path/to/work python3 build_dashboard_data.py [OUT_DIR]
  BENCH_WORK  work folder that holds staging/, analyst/ and lab/ (default: current directory)
  OUT_DIR     where to write the three files (default: this script's folder)

Sources (relative to BENCH_WORK):
  staging/data.json                        seasons + bench player-seasons (300+ bench min)
  analyst/proposal_1_playoff_minutes.json  playoff minutes per bench player-season (idea A1)
  analyst/proposal_2_team_bench_gap.json   team starters vs bench points per game (idea A2)
  lab/ideas/35_player_compare.json         role stats per bench player-season (500+ bench min)
  analyst/cache/ps.pkl                     player-season possessions/games, for points added per game
"""
import json
import math
import os
import sys

import pandas as pd

WORK = os.environ.get("BENCH_WORK", os.getcwd())
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(WORK, *a)


def load(*a):
    with open(P(*a)) as f:
        return json.load(f)


def dump(obj, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, separators=(",", ":"))


S = load("staging", "data.json")["seasons"]

# ---------- playoffs.json (A1: regular-season vs playoff minutes per game)
p1 = load("analyst", "proposal_1_playoff_minutes.json")
ev = p1["evidence"]
dump({"cols": ["p", "si", "t", "rs", "po"],
      "rows": [[r["player"], S.index(r["season"]), r["team"], r["rs_minutes_per_game"], r["playoff_minutes_per_game"]] for r in p1["data"]],
      "ev": {"n": ev["bench_players_on_playoff_teams"], "drop": ev["share_dropped_from_rotation_pct"], "cut": ev["trust_tier_cutoffs_crunch_share"],
             "tiers": {t["trust_tier"]: t["dropped_pct"] for t in ev["by_trust_tier"]}, "out_below_mpg": 5},
      "src": "analyst/proposal_1_playoff_minutes.json; bench = started <25% of games, 500+ RS minutes, team made playoffs; out of rotation = <5 playoff min/game"},
     "playoffs.json")

# ---------- teams.json (A2: starters vs bench points per game vs average)
p2 = load("analyst", "proposal_2_team_bench_gap.json")
dump({"cols": ["t", "si", "st", "bn", "bw", "wp"],
      "rows": [[r["team"], S.index(r["season"]), round(r["starters_pts_per_game_vs_avg"], 1), round(r["bench_pts_per_game_vs_avg"], 1),
                r["bench_wins_vs_avg"], r["win_pct"]] for r in p2["data"]],
      "ev": {"wpp": p2["evidence"]["wins_per_point_of_margin"]},
      "src": "analyst/proposal_2_team_bench_gap.json; points per game vs an average unit; wins = points x 2.39"},
     "teams.json")

# ---------- compare.json (Compare view: points added per game + role stats)
d = load("staging", "data.json")
D = pd.DataFrame(d["rows"], columns=d["cols"])
D["season"] = D.si.map(lambda i: S[i])
PS = pd.read_pickle(P("analyst", "cache", "ps.pkl"))
M = D.merge(PS[["player", "season", "games", "starts", "poss_bench"]], left_on=["p", "season"], right_on=["player", "season"], how="left")
# same formula as lab idea 19: impact x bench possessions per bench game / 100
M["pa"] = M.net * M.poss_bench / (M.games - M.starts).clip(lower=1) / 100
i35 = load("lab", "ideas", "35_player_compare.json")["data"]
R35 = pd.DataFrame(i35["rows"], columns=i35["cols"])
J = M.merge(R35[["player", "season", "pts36", "ts", "three_pct_of_fga", "rim_pct_of_fga", "self_created_pct", "ast36", "tov36", "fd36"]],
            left_on=["p", "season"], right_on=["player", "season"], how="left")
assert len(J) == len(D), "join changed the row count"


def r(x, n=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


dump({"cols": ["p", "si", "pa", "pts36", "ts", "three", "rim", "sc", "ast", "tov", "fd"],
      "rows": [[x.p, int(x.si), r(x.pa, 2), r(x.pts36), r(x.ts), r(x.three_pct_of_fga), r(x.rim_pct_of_fga), r(x.self_created_pct),
                r(x.ast36), r(x.tov36), r(x.fd36)] for x in J.itertuples()],
      "src": "pa = impact x bench possessions per bench game / 100 (same formula as lab idea 19, from analyst/cache/ps.pkl); role stats from lab/ideas/35_player_compare.json (500+ bench minutes only)"},
     "compare.json")

print(f"wrote playoffs.json, teams.json, compare.json to {OUT}")
