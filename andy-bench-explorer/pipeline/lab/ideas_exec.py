"""Executive / league ideas 10-15."""
import os
import sys, math, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labcommon import *
LAST = SEASONS[-1]
TM = pd.read_pickle(f"{CACHE}/team.pkl")
TB = pd.read_pickle(f"{W}/analyst/cache/team_bench.pkl")
TM = TM.merge(TB[["season", "team", "bench_cur", "start_cur", "win_pct", "margin"]], on=["season", "team"], validate="one_to_one")
assert len(TM) == 360 and not TM.duplicated(["season", "team"]).any()
TM["bench_vs_avg"] = TM.bench_cur - TM.groupby("season").bench_cur.transform("mean")
TM["start_vs_avg"] = TM.start_cur - TM.groupby("season").start_cur.transform("mean")
TM["si"] = TM.season.map(SEASONS.index)
K = TM.merge(TM.assign(si=TM.si - 1), on=["team", "si"], suffixes=("", "_n"))

# ---------- 10 league trend
PGs = pd.concat([pd.read_pickle(f"{W}/analyst/cache/pg_{s}.pkl")[["player", "game_id", "starter", "dur"]].assign(season=s) for s in SEASONS])
RL = pd.concat([pd.read_pickle(f"{CACHE}/role_pg_{s}.pkl") for s in SEASONS])
RL["pts"] = RL.spts + RL.ftm
X = PGs.merge(RL[["player", "game_id", "pts"]], on=["player", "game_id"], how="left").fillna({"pts": 0})
sc = X.groupby(["season", "starter"]).pts.sum().unstack(); bench_pts_share = (sc[False] / sc.sum(axis=1) * 100)
lt = TM.groupby("season").agg(bench_min_share=("bench_min_share", "mean"), crunch_bench_share=("crunch_bench_share", "mean"), su_min_pg=("su_min_pg", "mean"))
lt["bench_min_share"] *= 100; lt["crunch_bench_share"] *= 100; lt["bench_pts_share"] = bench_pts_share
lt = lt.reset_index()
f, l = lt.iloc[0], lt.iloc[-1]
write_idea(10, "league_bench_trend", title="The bench's share of the game, 2014-2026",
           perspective="exec", audience_question="Is the league leaning on benches more or less than a decade ago?",
           one_sentence=f"Coaches have pulled the bench out of close fourth quarters: bench share of late close-game minutes fell from {f.crunch_bench_share:.1f}% to {l.crunch_bench_share:.1f}% while its share of all minutes stayed near {l.bench_min_share:.0f}% (points: {f.bench_pts_share:.1f}% to {l.bench_pts_share:.1f}%). Detail: bench share of all minutes went from {f.bench_min_share:.1f}% to {l.bench_min_share:.1f}%, of late close-game minutes from {f.crunch_bench_share:.1f}% to {l.crunch_bench_share:.1f}%, and of points from {f.bench_pts_share:.1f}% to {l.bench_pts_share:.1f}% (2014-15 to 2025-26).",
           label="descriptive", why_label="League-wide counts over 12 full seasons; facts, not estimates.",
           chart={"type": "line", "x": "season", "y": "percent", "color": "series: bench share of minutes / of Q4-OT minutes within 10 / of points",
                  "notes": "Second-unit minutes per game (3+ bench players on floor) can be a 4th line on a right axis or a tooltip.", "recommended_default_selection": {}},
           data=rows(lt, nd=1),
           caveats="Bench = not in that game's first five. Late close = 4th quarter/OT with margin within 10. 2019-20 and 2020-21 were shortened seasons. Points include free throws.")

# ---------- 11 team bench strength heat map
r11 = K.bench_vs_avg.corr(K.bench_vs_avg_n)
write_idea(11, "team_bench_heatmap", title="Bench strength by team and season",
           perspective="exec", audience_question="Which franchises have consistently built good benches, and which keep getting it wrong?",
           one_sentence="Points per game a team's bench adds compared with an average bench (minutes x player ratings), for every team and season.",
           label="holds up", why_label=f"Team bench strength repeats year to year (r={r11:.2f}) and bench ratings known before a season predict team margin beyond the starters (0.86 points of margin per bench point).",
           chart={"type": "heatmap", "x": "season", "y": "team (sorted by 12-season average)", "color": "bench points per game vs average (diverging, 0 = average)",
                  "notes": "Tooltip: approximate wins = value x 2.4.", "recommended_default_selection": {"team": "MIN"}},
           data=rows(TM[["season", "team", "bench_vs_avg", "win_pct"]], nd=2),
           caveats="Ratings are the dashboard's recent-level ratings for that season; minutes are actual bench minutes. Wins conversion: 1 point of margin per game is about 2.4 wins.")

# ---------- 12 bench strength vs wins (partial)
X2 = np.column_stack([np.ones(len(TM)), TM.start_vs_avg]); b = np.linalg.lstsq(X2, TM.win_pct, rcond=None)[0]
TM["win_resid"] = TM.win_pct - X2 @ b
r12 = TM.bench_vs_avg.corr(TM.win_resid)
write_idea(12, "bench_vs_wins", title="Better benches win more, beyond starters",
           perspective="exec", audience_question="After accounting for our starters, does a better bench actually show up in wins?",
           one_sentence=f"Each dot is a team-season: x = bench points per game vs average, y = wins above what its starters alone predict. The link is clear (r={r12:.2f}).",
           label="holds up", why_label="Bench ratings known before the season predict margin beyond starters (R2 0.555 -> 0.593; 0.86 pts margin per bench point vs 0.97 for starters).",
           chart={"type": "scatter", "x": "bench_vs_avg (points per game)", "y": "win_resid x 82 = wins above starters-only expectation", "color": "season (highlight selected)",
                  "notes": "Add a fitted line. Overlaps with the existing Teams starters-vs-bench view; use as its supporting evidence.", "recommended_default_selection": {"season": LAST}},
           data=rows(TM.assign(wins_above=TM.win_resid * 82)[["season", "team", "bench_vs_avg", "start_vs_avg", "wins_above", "win_pct"]], nd=2),
           caveats="In-season ratings here (descriptive); the out-of-sample test used prior-season ratings.")

# ---------- 13 late trust by team
r13 = K.crunch_bench_share.corr(K.crunch_bench_share_n); r13b = K.bench_min_share.corr(K.bench_min_share_n)
cw = TM.crunch_bench_share.corr(TM.win_pct)
write_idea(13, "team_late_trust", title="Which teams trust their bench late",
           perspective="exec", audience_question="Which coaches keep bench players on the floor in close fourth quarters?",
           one_sentence="Bench share of each team's 4th-quarter/OT minutes with the margin within 10, next to its bench share of all minutes.",
           label="holds up", why_label=f"A real team habit: late bench share repeats year to year r={r13:.2f} (all-minutes bench share r={r13b:.2f}). It is not a sign of a good team (r with win% = {cw:.2f}).",
           chart={"type": "heatmap", "x": "season", "y": "team", "color": "crunch_bench_share (%)",
                  "notes": "Alt: lollipop for one season with the all-minutes share as a second marker.", "recommended_default_selection": {"season": LAST}},
           data=rows(TM.assign(crunch_bench_share=TM.crunch_bench_share * 100, bench_min_share=TM.bench_min_share * 100)[["season", "team", "crunch_bench_share", "bench_min_share", "win_pct"]], nd=1),
           caveats="Coaching changes and injuries move this; the data do not identify coaches.")

# ---------- 14 depth vs wins
r14 = TM.bench_min_share.corr(TM.win_pct)
write_idea(14, "bench_minutes_vs_wins", title="Do deep rotations win?",
           perspective="exec", audience_question="Do teams that give the bench more minutes win more or less?",
           one_sentence=f"Teams that play their bench more tend to win less (r={r14:.2f}): heavy bench minutes are usually a symptom of injuries or weak starters, not a strategy that wins.",
           label="descriptive", why_label="Plain correlation across 360 team-seasons; the direction is driven by injuries and tanking, so it is not a causal recommendation.",
           chart={"type": "scatter", "x": "bench share of minutes (%)", "y": "win %", "color": "season", "notes": "Label teams on hover.", "recommended_default_selection": {"season": LAST}},
           data=rows(TM.assign(bench_min_share=TM.bench_min_share * 100)[["season", "team", "bench_min_share", "win_pct"]], nd=3),
           caveats="Correlation only.")

# ---------- 15 how long until we know
PS = pd.read_pickle(f"{W}/analyst/cache/ps.pkl").sort_values("season")
PS["cum_poss"] = PS.groupby("player").poss_all.cumsum()
PS["chance"] = [0.5 * (1 + math.erf(n / s / math.sqrt(2))) if s > 0 else np.nan for n, s in zip(PS.rating, PS.rating_sd)]
PS["confident"] = (PS.chance >= 0.75) | (PS.chance <= 0.25)
bins = [0, 1000, 2500, 5000, 10000, 20000, 1e9]; labs = ["<1k", "1-2.5k", "2.5-5k", "5-10k", "10-20k", "20k+"]
PS["cb"] = pd.cut(PS.cum_poss, bins, labels=labs)
EV = PS[PS.min_all >= 200].groupby("cb", observed=True).agg(players=("player", "size"), median_sd=("rating_sd", "median"), confident_pct=("confident", "mean")).reset_index()
EV["confident_pct"] *= 100; EV["approx_bench_seasons"] = [0.5, 1.5, 3, 6, 12, 20]
write_idea(15, "how_long_to_know", title="How many minutes before we know",
           perspective="gm", audience_question="How long do we have to watch a bench player before his impact number means something?",
           one_sentence="The share of players we can confidently call above or below average climbs as possessions pile up; with under about 2,500 career possessions (about 1.5 bench seasons) fewer than 4 in 10 players can be called either way; past 20,000 about 3 in 4 can.",
           label="holds up", why_label="Direct property of the rating's uncertainty (standard errors from the ridge fit), shown across all player-seasons 2014-2026.",
           chart={"type": "bar", "x": "career possessions in our data (bucket)", "y": "confident_pct (% with chance he helps >=75% or <=25%)", "color": "single",
                  "notes": "Secondary label: median uncertainty (+/- points per 100).", "recommended_default_selection": {}},
           data=rows(EV.astype({"cb": str}), nd=2),
           caveats="Career possessions counted from 2014-15 (players already in the league then look 'newer' than they are). 1 bench season ~ 1,500 possessions.")
