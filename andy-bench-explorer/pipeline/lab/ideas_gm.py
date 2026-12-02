"""GM ideas 16-21, carry-overs 22-23 and rejected ideas 24-28 (evidence from analyst/)."""
import os
import sys, json, math, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labcommon import *
LAST = SEASONS[-1]
PS = pd.read_pickle(f"{W}/analyst/cache/ps.pkl"); PS["si"] = PS.season.map(SEASONS.index)
RT = pd.read_pickle(f"{W}/out/ratings.pkl"); plain = RT["plain"]
M = pd.read_csv(f"{W}/out/bench_metrics_by_season.csv")
phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))

# ---------- 16 career arc (delta method)
PS["plain"] = [plain[s].net.get(p, np.nan) for p, s in zip(PS.player, PS.season)]
first = PS[PS.min_all >= 100].groupby("player").si.min()
PS["yr"] = PS.si - PS.player.map(first) + 1
E = PS[(PS.min_all >= 500) & (PS.player.map(first) >= 1)]
J = E.merge(E.assign(si=E.si - 1)[["player", "si", "plain", "resid_all"]], on=["player", "si"], suffixes=("", "_n"))
J["d"] = J.plain_n - J.plain
arc = J.groupby("yr").agg(pairs=("d", "size"), change=("d", "mean"), se=("d", lambda x: x.std() / np.sqrt(len(x)))).reset_index()
arc = arc[arc.pairs >= 30]; arc["to_year"] = arc.yr + 1
arc["cum"] = arc.change.cumsum()
car = PS[(PS.min_all >= 300) & (PS.player.map(first) >= 1)][["player", "season", "yr", "rating", "start_share", "min_bench"]]
car = car[car.player.isin(PS[PS.min_bench >= 500].player)]
write_idea(16, "career_arc", title="The typical bench player's career arc",
           perspective="gm", audience_question="At what point in a career do players usually improve or decline?",
           one_sentence="Average year-to-year change in one-season impact by years in the league: the big jump is from year 1 to year 2 (about +0.5 per 100), small gains continue to about year 6, and after year 7-9 the change turns negative.",
           label="descriptive", why_label=f"Within-player changes (same player, consecutive seasons) for players who entered the data in 2015-16 or later; {int(arc.pairs.sum())} season pairs. Reliable as a league pattern; each step has a standard error shown.",
           chart={"type": "line", "x": "years in league (from first season in data)", "y": "cumulative change in impact (points per 100)", "color": "league curve; optional selected player's ratings overlaid",
                  "notes": "Draw +/-1 se band from 'se'. Player overlay uses players[] (rating by years in league).", "recommended_default_selection": {"player": "Naz Reid"}},
           data={"arc": rows(arc[["yr", "to_year", "pairs", "change", "se", "cum"]], nd=2), "players": rows(car, nd=2)},
           caveats="'Years in league' is counted from the first season in our data (2015-16 or later), so veterans who were already playing in 2014-15 are excluded. No age data. Players who wash out early drop from the sample (the delta method limits but does not remove this).")

# ---------- 17 consistency
PG = pd.concat([pd.read_pickle(f"{W}/analyst/cache/pg_{s}.pkl") for s in SEASONS])
B = PG[(~PG.starter) & (PG.poss >= 8)].copy(); B["r100"] = B.marg / B.poss * 100
g = B.groupby(["season", "player"])
C = pd.DataFrame({"n": g.size(), "sd": g.r100.std(), "mposs": g.poss.mean()}).reset_index()
C = C[C.n >= 30]
# expected spread from pure noise: per-game noise variance ~ k/poss; k from league
k = (B.r100 - B.groupby(["season", "player"]).r100.transform("mean")).pow(2).mul(B.poss).mean()
C["sd_noise"] = np.sqrt(k / C.mposs); C["excess"] = C.sd - C.sd_noise
r17, n17, _ = yoy(C, "excess")
write_idea(17, "consistency", title="Game-to-game consistency",
           perspective="gm", audience_question="Is he steady every night or boom-or-bust?",
           one_sentence="Spread of a bench player's game-by-game plus-minus per 100 possessions, minus the spread expected from his minutes alone.",
           label="don't use", why_label=f"After removing the spread that short minutes create, the remaining 'consistency' does not repeat (year-to-year r={r17:.2f}, {n17} pairs). Night-to-night swings are noise.",
           chart={"type": "strip", "x": "excess spread", "y": "season", "color": "", "notes": "Not recommended.", "recommended_default_selection": {}},
           data={}, caveats="Games with 8+ possessions; 30+ such bench games per season.")

# ---------- 18 role path
RPth = PS[PS.player.isin(PS[PS.min_bench >= 500].player) & (PS.games >= 10)][["player", "season", "team_main", "games", "starts", "start_share"]]
nseason = RPth.groupby("player").size(); RPth = RPth[RPth.player.map(nseason) >= 2]
# transitions
T = PS[PS.games >= 20].copy(); T["role"] = np.select([T.start_share < 0.25, T.start_share > 0.75], ["bench", "starter"], "mixed")
TT = T.merge(T.assign(si=T.si - 1)[["player", "si", "role"]], on=["player", "si"], suffixes=("", "_n"))
trans = pd.crosstab(TT.role, TT.role_n, normalize="index").mul(100).round(1)
write_idea(18, "role_path", title="Bench, starter, or both: his role path",
           perspective="gm", audience_question="Has he been moving toward a starting role or settling in as a reserve?",
           one_sentence=f"Share of games started in each season for a player. League-wide, a bench player stays on the bench next year {trans.loc['bench','bench']:.0f}% of the time and becomes a regular starter {trans.loc['bench','starter']:.0f}% of the time.",
           label="descriptive", why_label="Counts of games started; facts. The transition table gives base rates for how often bench players move up.",
           chart={"type": "bar", "x": "season", "y": "start_share (0-1) for one player, bar width or label = games", "color": "bench (<25%) / mixed / starter (>75%)",
                  "notes": "Pair with the existing career line. Show the transition base rates as a small note.", "recommended_default_selection": {"player": "Naz Reid"}},
           data={"players": rows(RPth, nd=2), "transition_pct": {"from": list(trans.index), "to": list(trans.columns), "pct": trans.values.tolist()}},
           caveats="Role = share of games he started that season (20+ games for the base rates). Players with 500+ bench minutes in at least one season and 2+ seasons in the data.")

# ---------- 19 points added per game off the bench
V = PS[PS.min_bench >= 500].copy()
V["bench_pg_poss"] = V.poss_bench / (V.games - V.starts).clip(lower=1)
V["pts_added_pg"] = V.rating * V.bench_pg_poss / 100
V["chance"] = [phi(n / s) for n, s in zip(V.rating, V.rating_sd)]
r19, n19, _ = yoy(V, "pts_added_pg")
top = pd.concat([V.sort_values("pts_added_pg", ascending=False).groupby("season").head(12), V.sort_values("pts_added_pg").groupby("season").head(8)])
write_idea(19, "points_added_per_game", title="Points he adds per game off the bench",
           perspective="gm", audience_question="Given how much he plays, how many points per game does he add or cost us?",
           one_sentence="Impact rating times his bench possessions per game: turns 'per 100 possessions' into points per game, so a great 8-minute player and a decent 25-minute player can be compared.",
           label="holds up", why_label=f"Built on the dashboard's recent-level rating and actual minutes; repeats year to year r={r19:.2f} ({n19} pairs). Part of that is by design: the rating already blends past seasons.",
           chart={"type": "lollipop", "x": "points added per game (0 = average player)", "y": "player (top 12 and bottom 8 for the season)", "color": "chance he helps",
                  "notes": "Tooltip: rating, bench poss per game.", "recommended_default_selection": {"season": LAST}},
           data=rows(top[["season", "team_main", "player", "rating", "bench_pg_poss", "pts_added_pg", "chance"]].rename(columns={"team_main": "team"}), nd=2),
           caveats="Average player = 0, so a replacement-level bench player is below 0. Bench games only.")

# ---------- 20 underused players
V["mpg"] = V.min_bench / (V.games - V.starts).clip(lower=1)
med = V.groupby("season").mpg.transform("median")
V["underused"] = (V.chance >= 0.75) & (V.mpg < med)
N = V.merge(PS.assign(si=PS.si - 1)[["player", "si", "min_all", "games", "resid_all", "poss_all"]], on=["player", "si"], suffixes=("", "_n"))
N["mpg_n"] = N.min_all_n / N.games_n
uu = N.groupby("underused").agg(n=("player", "size"), mpg=("mpg", "mean"), mpg_next=("mpg_n", "mean"), next_impact=("resid_all_n", "mean"), rating=("rating", "mean"))
r20 = V.rating.corr(V.mpg)
write_idea(20, "impact_vs_minutes", title="Underused: good impact, few minutes",
           perspective="gm", audience_question="Who is earning more minutes than his coach gives him?",
           one_sentence=f"Each dot is a bench player: x = bench minutes per game, y = impact. Dots high and left are 'underused'; next season those players beat other bench players ({uu.loc[True,'next_impact']:+.1f} vs {uu.loc[False,'next_impact']:+.1f} per 100), but by only about a third of the rating gap.",
           label="descriptive", why_label=f"Minutes track impact only loosely (r={r20:.2f}). The 'underused' group (chance he helps 75%+, below-median minutes, n={int(uu.loc[True,'n'])}) did beat other bench players next season out of sample, but the edge shrank from {uu.loc[True,'rating']-uu.loc[False,'rating']:.1f} to {uu.loc[True,'next_impact']-uu.loc[False,'next_impact']:.1f} per 100, so treat it as a lead to check, not a verdict.",
           chart={"type": "scatter", "x": "mpg (bench minutes per game)", "y": "rating (points per 100)", "color": "underused flag",
                  "notes": "Shade the upper-left box (chance >= 75%, minutes below the season median).", "recommended_default_selection": {"season": LAST, "team": "MIN"}},
           data={"players": rows(V[["season", "team_main", "player", "mpg", "rating", "chance", "underused"]].rename(columns={"team_main": "team"}), nd=2),
                 "next_season_check": rows(uu.reset_index(), nd=2)},
           caveats="Similar to the existing impact-vs-coach-trust scatter but uses minutes instead of late-game trust; could be a toggle on that chart. Next-season impact is lineup-adjusted with prior ratings.")

# ---------- 21 garbage-time share
Mb = M[M["min"] >= 500].copy()
r21, n21, _ = yoy(Mb, "blowout_share")
cr = Mb.blowout_share.corr(Mb.rapm_season)
Mb = Mb.merge(PS[["player", "season", "team_main"]], on=["player", "season"], how="left")
write_idea(21, "garbage_time_share", title="How much of his time is garbage time",
           perspective="gm", audience_question="Are his minutes real, or mostly in blowouts?",
           one_sentence="Share of a bench player's minutes in stints that started with the game already a blowout (20+, or 16+ after halftime); high values mean his raw numbers come from games already decided.",
           label="descriptive", why_label=f"A deployment fact, moderately stable: repeats year to year r={r21:.2f} ({n21} pairs); lower-rated players get more of it (r={cr:.2f} with rating).",
           chart={"type": "bar", "x": "garbage-time share (%)", "y": "player (one team-season)", "color": "league median line", "notes": "Sort descending.",
                  "recommended_default_selection": {"season": LAST, "team": "MIN"}},
           data=rows(Mb[["season", "team_main", "player", "min", "blowout_share"]].rename(columns={"team_main": "team"}), nd=1),
           caveats="State is taken at the start of each bench stint.")

# ---------- 22 portability (from analyst)
P3 = json.load(open(f"{W}/analyst/proposal_3_portability.json"))
write_idea(22, "portability", title="Does his number travel to a new role?",
           perspective="gm", audience_question="If we promote him or trade for him, will his impact hold up?",
           one_sentence=P3["one_sentence"], label="holds up",
           why_label="Out-of-sample next-season test on 1,067 bench player-seasons: promoted players keep their rating (slope 0.87); team changers come in 0.77 per 100 below it (90% CI -1.13 to -0.39). Raw plus-minus drops 1.6 on promotion while the rating does not.",
           chart={"type": "dot_range", "x": "next-season impact minus rating (points per 100)", "y": "scenario", "color": "", "notes": "Zero line = performed as rated.", "recommended_default_selection": {}},
           data={"groups": P3["data"]}, caveats=P3["evidence"]["caveat"])

# ---------- 23 playoff minutes (from analyst)
P1 = json.load(open(f"{W}/analyst/proposal_1_playoff_minutes.json"))
pr = [r for r in P1["data"] if r["season"] in SEASONS[-4:]]
keep = ["player", "season", "team", "coach_trust_crunch_share", "playoff_minutes_kept_pct", "dropped_from_rotation", "rs_minutes_per_game", "playoff_minutes_per_game"]
write_idea(23, "playoff_minutes_kept", title="Who keeps his minutes in the playoffs",
           perspective="gm", audience_question="Is this bench player a playoff piece or a regular-season-only piece?",
           one_sentence=P1["one_sentence"], label="holds up",
           why_label="36% of regular-season bench players on playoff teams drop out of the rotation; by coach-trust tier 56% / 38% / 14% (low/mid/high). Minutes kept repeats r=0.29.",
           chart={"type": "scatter", "x": "coach_trust_crunch_share", "y": "playoff_minutes_kept_pct", "color": "dropped_from_rotation",
                  "notes": "Explorer already has a playoff-minutes column; this is the evidence chart. Full 12-season rows are in analyst/proposal_1_playoff_minutes.json.", "recommended_default_selection": {"season": LAST}},
           data={"tiers": P1["evidence"]["by_trust_tier"], "players": rows(pd.DataFrame(pr)[keep], nd=1)}, caveats="Playoffs (explicitly). DNPs count as 0 minutes.")

# ---------- 24-28 rejected (evidence)
SPL = json.load(open(f"{W}/analyst/res_splits.json")); PRS = json.load(open(f"{W}/analyst/res_playoffs.json")); PAI = json.load(open(f"{W}/analyst/res_pairs.json"))
base = dict(label="don't use", data={}, chart={"type": "table", "x": "", "y": "", "color": "", "notes": "Not recommended; evidence only.", "recommended_default_selection": {}})
write_idea(24, "foul_trouble_ready", title="Ready when a starter is in foul trouble", perspective="coach",
           audience_question="Who plays well when he is thrown in because a starter picked up early fouls?",
           one_sentence=f"Foul-trouble stints are fine league-wide ({SPL['FT']['league_impact_situation']:+.1f} vs {SPL['FT']['league_impact_other']:+.1f} per 100 in other bench minutes), but no player is reliably better or worse in them.",
           why_label=f"Player gap repeats r={SPL['FT']['gap_yoy_r']}, split-half r={SPL['FT']['gap_split_half_r_pooled']}; median only {SPL['FT']['median_poss_situation']} possessions a season.",
           caveats="Trouble = 2nd foul in Q1 or 3rd in Q2 followed by a substitution within 30 s.", **base)
write_idea(25, "vs_starters_split", title="Does he hold up against starters?", perspective="gm",
           audience_question="Can he handle the opponent's starters, i.e. a bigger role?",
           one_sentence=f"Every bench player does a bit worse against 3+ opposing starters ({SPL['VS']['league_impact_situation']:+.1f} vs {SPL['VS']['league_impact_other']:+.1f} per 100), but the size of that drop is not a player trait.",
           why_label=f"Player gap repeats r={SPL['VS']['gap_yoy_r']} (split-half {SPL['VS']['gap_split_half_r_pooled']}). Use the overall rating instead (promoted players keep it, idea 22).", caveats="", **base)
write_idea(26, "minutes_elasticity", title="Does he hold up with more minutes?", perspective="coach",
           audience_question="When a starter is out and he plays more, does his impact hold?",
           one_sentence="When a usual starter is out, bench players play about 1 minute more and the league dips slightly, but individual players' response is not repeatable.",
           why_label=f"Player gap repeats r={SPL['EL']['gap_yoy_r']} (split-half {SPL['EL']['gap_split_half_r_pooled']}).", caveats="Uses absences (not his own minutes) to avoid 'plays more because he is playing well' bias.", **base)
write_idea(27, "playoff_riser", title="Playoff riser or shrinker", perspective="gm",
           audience_question="Does he raise his game in the playoffs?",
           one_sentence="Playoff impact above or below the regular-season rating is noise; the rating itself carries into the playoffs about as well as into next season.",
           why_label=f"Riser score repeats r={PRS['riser_repeat']['r_consecutive']} (consecutive seasons), r={PRS['riser_repeat']['r_next_appearance']} (next appearance).", caveats="Median 286 playoff possessions per player-season.", **base)
write_idea(28, "pair_chemistry", title="Bench-starter chemistry pairs", perspective="coach",
           audience_question="Which bench player fits best with which starter?",
           one_sentence="How a bench-starter pair does together beyond their individual ratings does not carry from one season to the next.",
           why_label=f"Same pair, same team, next season r={PAI['fit_yoy_r']} ({PAI['yoy_pairs']} pairs); within-season split-half r={PAI['split_half_r']}.", caveats="300+ shared possessions.", **base)
