"""Ideas 08 (who he plays against) and 09 (rotation availability)."""
import os
import sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labcommon import *
LAST = SEASONS[-1]
PS = pd.read_pickle(f"{W}/analyst/cache/ps.pkl")
M = pd.read_csv(f"{W}/out/bench_metrics_by_season.csv")
Mb = M[M["min"] >= 500].merge(PS[["player", "season", "team_main", "rating"]], on=["player", "season"], how="left")
r8, n8, _ = yoy(Mb, "opp_starters"); c8 = Mb.opp_starters.corr(Mb.rating)
write_idea(8, "opponent_starters_faced", title="Does he face starters or benches?",
           perspective="coach", audience_question="When he plays, is he up against the other team's starters or its reserves?",
           one_sentence="Average number of opposing starters on the floor during his bench minutes (0-5; league bench average about 2): high means he is tested against front-line players, low means his numbers come mostly against other benches.",
           label="holds up", why_label=f"Repeats year to year r={r8:.2f} ({n8} pairs). It is context for his rating, not a skill (his performance split vs starters does not repeat, idea 25).",
           chart={"type": "strip", "x": "opposing starters faced (avg, 0-5)", "y": "season or team", "color": "rating sign", "notes": "Highlight selected player; vertical line at league average.",
                  "recommended_default_selection": {"season": LAST, "team": "MIN"}},
           data=rows(Mb[["season", "team_main", "player", "min", "opp_starters", "rating"]].rename(columns={"team_main": "team"}), nd=2),
           caveats="Ratings already adjust for opponents; this shows the context behind them.")
# availability: share of team games (while on the team) in which he played
rows_ = []
for s in SEASONS:
    pg = pd.read_pickle(f"{W}/analyst/cache/pg_{s}.pkl")
    tg = pg.groupby("team").game_id.unique()
    sp = pg.groupby(["player", "team"]).agg(first=("game_id", "min"), last=("game_id", "max"), played=("game_id", "nunique"), starts=("starter", "sum"), dur=("dur", "sum")).reset_index()
    sp["span"] = [int(((tg[t] >= a) & (tg[t] <= b)).sum()) for t, a, b in zip(sp.team, sp["first"], sp["last"])]
    sp = sp.sort_values("dur").drop_duplicates("player", keep="last"); sp["season"] = s; rows_.append(sp)
AV = pd.concat(rows_).merge(PS[["player", "season", "min_bench", "start_share"]], on=["player", "season"])
AV = AV[(AV.min_bench >= 500) & (AV.start_share < 0.5)].copy()
AV["avail"] = AV.played / AV.span * 100
r9, n9, _ = yoy(AV, "avail")
write_idea(9, "rotation_availability", title="How often he is actually in the rotation",
           perspective="gm", audience_question="Can we count on him playing most nights, or is he in and out of the rotation?",
           one_sentence="Share of his team's games (while he was on the roster) in which he got on the floor; low values mean injuries, DNPs, or a coach who uses him only for certain matchups.",
           label="descriptive", why_label=f"Facts from box participation; moderately stable (year-to-year r={r9:.2f}, {n9} pairs). It cannot separate injury from coach's choice.",
           chart={"type": "bar", "x": "availability (% of team games played)", "y": "player (one team-season)", "color": "start share", "notes": "Sort descending.",
                  "recommended_default_selection": {"season": LAST, "team": "MIN"}},
           data=rows(AV[["season", "team", "player", "played", "span", "avail"]], nd=1),
           caveats="Mainly-bench players (started under half his games) with 500+ bench minutes. Span = team games between his first and last appearance for that team.")
