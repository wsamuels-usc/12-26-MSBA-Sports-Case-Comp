"""Coach-perspective ideas 01-07."""
import os
import sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labcommon import *
PS = pd.read_pickle(f"{W}/analyst/cache/ps.pkl")
ELIG = PS[PS.min_bench >= 500][["player", "season", "min_bench", "team_main", "rating"]]
ST = pd.read_pickle(f"{CACHE}/stints.pkl"); ST["min"] = ST.dur / 60
LAST = SEASONS[-1]
DEF_TEAM = "MIN"; DEF_PLAYER = "Naz Reid"

# ---------------- 01 rotation clock (player)
C = pd.read_pickle(f"{CACHE}/clock.pkl").reset_index().rename(columns={"index": "player"})
C = C.merge(ELIG[["player", "season", "min_bench"]], on=["player", "season"])
fc = ST[ST.period <= 4].groupby(["season", "player", "game_id"]).g0.min().reset_index()
fc = fc.groupby(["season", "player"]).g0.median().div(60).rename("first_in").reset_index()
C = C.merge(fc, on=["season", "player"], how="left")
r_fc, n_fc, _ = yoy(C, "first_in")
wcols = list(range(16))
C["clock"] = C[wcols].astype(int).values.tolist()
d = rows(C[["season", "team", "player", "games", "first_in", "clock"]].sort_values(["season", "team", "first_in"]), nd=1)
write_idea(1, "rotation_clock", title="When each bench player is on the floor",
           perspective="coach", audience_question="When in the game does my coach (or the opponent's) actually use each bench player?",
           one_sentence="Each row is a bench player and each cell a 3-minute window of regulation: darker means he is on the floor in that window in more of his bench games.",
           label="descriptive", why_label=f"True description of deployment, no skill claim. A player's typical first check-in minute repeats year to year (r={r_fc:.2f}, {n_fc} pairs), so the pattern is a real habit of the rotation.",
           chart={"type": "heatmap", "x": "3-minute window of regulation (0 = tip-off, 16 windows; quarter breaks after windows 4, 8, 12)",
                  "y": "player (sorted by typical first check-in minute)", "color": "clock value = % of time on the floor in that window over his bench games (0-100)",
                  "notes": "One team-season at a time; draw quarter lines. Tooltip: first_in = median game minute of first check-in.",
                  "recommended_default_selection": {"season": LAST, "team": DEF_TEAM}},
           data=d, caveats="Bench games only (games he did not start). Overtime is excluded. Players with 500+ bench minutes in the season. A traded player appears under the team he played most of his bench games for.")

# ---------------- 02 team bench clock
TC = pd.read_pickle(f"{CACHE}/team_clock.pkl")
TC["nb"] = TC.nb.round(2)
P = TC.pivot_table(index=["season", "team"], columns="mb", values="nb").reset_index()
P["by_min"] = P[list(range(48))].values.round(2).tolist()
TM = pd.read_pickle(f"{CACHE}/team.pkl")
P = P.merge(TM[["season", "team", "bench_min_share"]], on=["season", "team"])
lg = TC.groupby(["season", "mb"]).nb.mean().unstack().round(2)
write_idea(2, "team_bench_clock", title="Bench players on the floor, minute by minute",
           perspective="coach", audience_question="How does each team stagger its bench through the game compared with the league?",
           one_sentence="Average number of bench players on the floor in each game minute: most teams go bench-heavy at the end of the 1st and 3rd quarters, and teams differ in how much.",
           label="descriptive", why_label="A true description of rotation habits; it makes no claim about whether the pattern helps. Team bench minute share repeats year to year (see idea 13).",
           chart={"type": "heatmap", "x": "game minute 1-48", "y": "team", "color": "average bench players on floor (0-5)",
                  "notes": "One season at a time; add the league average as a top row ('league'). Quarter lines at 12/24/36.",
                  "recommended_default_selection": {"season": LAST}},
           data={"teams": rows(P[["season", "team", "bench_min_share", "by_min"]], nd=3), "league": {s: lg.loc[s].tolist() for s in lg.index}},
           caveats="Regulation only. Bench = not in that game's first five.")

# ---------------- 03 stint pattern
G = ST.groupby(["season", "player"]).agg(stints=("dur", "size"), avg_stint=("min", "mean"), games=("game_id", "nunique")).reset_index()
G["stints_pg"] = G.stints / G.games
G = G.merge(fc, on=["season", "player"]).merge(ELIG[["player", "season", "team_main", "min_bench"]], on=["player", "season"])
r_len, n_len, _ = yoy(G, "avg_stint"); r_spg, _, _ = yoy(G, "stints_pg")
G["mpg"] = G.min_bench / G.games
write_idea(3, "stint_pattern", title="How long his bench stints last",
           perspective="coach", audience_question="Is he used in short bursts or long runs, and how early does he come in?",
           one_sentence="Each dot is a bench player: x = typical first check-in minute, y = average stint length; short-burst specialists sit low, long-run backups sit high.",
           label="holds up", why_label=f"Deployment habit, not a skill. Average stint length repeats year to year r={r_len:.2f} and stints per game r={r_spg:.2f} ({n_len} pairs).",
           chart={"type": "scatter", "x": "first_in (median game minute of first check-in)", "y": "avg_stint (minutes)", "color": "team (highlight selected team)",
                  "notes": "Size = bench minutes per game. Tooltip stints per game.", "recommended_default_selection": {"season": LAST, "team": DEF_TEAM}},
           data=rows(G[["season", "team_main", "player", "first_in", "avg_stint", "stints_pg", "mpg"]].rename(columns={"team_main": "team"}), nd=1),
           caveats="A stint = continuous time on the floor within one quarter (quarter breaks split stints). Bench games only.")

# ---------------- 04 fatigue curve
F = pd.read_pickle(f"{CACHE}/fatigue.pkl")
lgF = F.groupby("fb").agg(poss=("poss", "sum"), marg=("marg", "sum"), resid=("resid", "sum"))
lgF["raw"] = lgF.marg / lgF.poss * 100; lgF["adj"] = lgF.resid / lgF.poss * 100
lgFs = F.groupby(["season", "fb"]).agg(poss=("poss", "sum"), resid=("resid", "sum")); lgFs["adj"] = lgFs.resid / lgFs.poss * 100
# player-level: late (6+) minus early (0-6) adjusted
pf = F.assign(late=F.fb.isin(["6-9", "9+"])).groupby(["season", "player", "late"]).agg(poss=("poss", "sum"), resid=("resid", "sum")).unstack("late")
pf.columns = [f"{a}_{'late' if b else 'early'}" for a, b in pf.columns]
pf = pf[(pf.poss_late >= 200) & (pf.poss_early >= 300)].reset_index()
pf["fade"] = pf.resid_late / pf.poss_late * 100 - pf.resid_early / pf.poss_early * 100
r_fade, n_fade, _ = yoy(pf, "fade")
share_long = ST.groupby("season").apply(lambda x: (x.dur >= 540).mean(), include_groups=False)
write_idea(4, "fatigue_curve", title="Does the bench fade late in a stint?",
           perspective="coach", audience_question="Do bench players get worse the longer they stay on the floor?",
           one_sentence="League-wide there is no clear fade: bench players' adjusted margin per 100 possessions is " + ", ".join(f"{a:+.1f} ({b} min)" for a, b in zip(lgF.adj, lgF.index.astype(str))) + "; and long stints are ones the coach chose to extend, so this cannot rate individual stamina.",
           label="don't use", why_label=f"Selection: coaches pull players who are struggling, so long stints are survivors. A player's own 'fade' does not repeat (year-to-year r={r_fade:.2f}, {n_fade} pairs).",
           chart={"type": "line", "x": "minutes into stint (0-3, 3-6, 6-9, 9+)", "y": "adjusted margin per 100 possessions", "color": "season (light) + all-season (bold)",
                  "notes": "League only, no player selector.", "recommended_default_selection": {"season": "all"}},
           data={"league": rows(lgF.reset_index()[["fb", "poss", "raw", "adj"]].astype({"fb": str})),
                 "by_season": rows(lgFs.reset_index().astype({"fb": str})[["season", "fb", "adj"]]),
                 "player_fade_yoy_r": r_(r_fade, 3), "pairs": n_fade, "share_stints_9min_plus": r_(share_long.mean(), 3)},
           caveats="Adjusted = margin minus what the 10 players' prior ratings predict. Within a stint, the later bins only contain stints the coach chose to extend.")

# ---------------- 05 deployment by score at entry
ST["bucket"] = np.select([ST.lead0 >= 6, ST.lead0 <= -6], ["lead6", "trail6"], "close")
D = ST.groupby(["season", "player", "bucket"]).dur.sum().unstack(fill_value=0)
D = D.div(D.sum(1), axis=0).mul(100).reset_index()
D = D.merge(ELIG[["player", "season", "team_main"]], on=["player", "season"])
D["tilt"] = D.lead6 - D.trail6
TB = ST.groupby(["season", "team", "bucket"]).dur.sum().unstack(fill_value=0); TB = TB.div(TB.sum(1), axis=0).mul(100)
TB["team_tilt"] = TB.lead6 - TB.trail6
D = D.join(TB.team_tilt, on=["season", "team_main"]); D["tilt_vs_team"] = D.tilt - D.team_tilt
r_t, n_t, _ = yoy(D, "tilt"); r_tt, n_tt, _ = yoy(D, "tilt_vs_team")
lgD = ST.groupby(["season", "bucket"]).dur.sum().unstack(); lgD = lgD.div(lgD.sum(1), axis=0).mul(100).round(1)
write_idea(5, "entry_score_mix", title="Score when he checks in",
           perspective="coach", audience_question="Does the coach bring him in when the team is ahead, close, or behind?",
           one_sentence="Share of each bench player's minutes by the score when his stint started (up 6+, within 5, down 6+), next to the league mix.",
           label="descriptive", why_label=f"True deployment fact. The raw mix repeats (r={r_t:.2f}) mostly because good teams lead more; relative to his own team's bench mix it repeats only r={r_tt:.2f}, so 'used when ahead' is mostly a team effect, not a player role. Performance by entry score is NOT a skill (comeback vs lead-protect r=0.04).",
           chart={"type": "stacked_bar", "x": "share of bench minutes (%)", "y": "player (one team-season)", "color": "lead6 / close / trail6",
                  "notes": "Add a 'league' bar and a 'team bench' bar at the top. Sort by trail6.", "recommended_default_selection": {"season": LAST, "team": DEF_TEAM}},
           data={"players": rows(D[["season", "team_main", "player", "lead6", "close", "trail6", "tilt_vs_team"]].rename(columns={"team_main": "team"}), nd=1),
                 "teams": rows(TB.reset_index()[["season", "team", "lead6", "close", "trail6"]], nd=1), "league": rows(lgD.reset_index()[["season", "lead6", "close", "trail6"]], nd=1)},
           caveats="Score = team margin at the moment the stint started. Bench games only, players with 500+ bench minutes.")

# ---------------- 06 second unit
TM["su_net"] = TM.su_marg / TM.su_poss * 100; TM["su_adj"] = TM.su_resid / TM.su_poss * 100
TM["si"] = TM.season.map(SEASONS.index)
K = TM.merge(TM.assign(si=TM.si - 1), on=["team", "si"], suffixes=("", "_n"))
r_su = K.su_net.corr(K.su_net_n); r_sua = K.su_adj.corr(K.su_adj_n)
odd_net = TM.su_marg_odd / TM.su_poss_odd * 100; even_net = (TM.su_marg - TM.su_marg_odd) / (TM.su_poss - TM.su_poss_odd) * 100
sh = odd_net.corr(even_net)

write_idea(6, "second_unit_margin", title="How the second unit does (3+ starters sitting)",
           perspective="coach", audience_question="When three or more of my starters sit, do we hold the lead or give it away?",
           one_sentence="Team point margin per 100 possessions while 3+ bench players are on the floor, raw and adjusted for the players' known quality, with minutes per game.",
           label="descriptive",
           why_label=f"Describes this season's second unit, not a lasting team trait. Within a season, odd vs even games agree (r={sh:.2f}), so a season's number is real. It carries over to next season less (raw r={r_su:.2f}, adjusted r={r_sua:.2f}) ; once player quality is removed, nothing team-specific carries over.",
           chart={"type": "dot_range", "x": "second-unit margin per 100 possessions", "y": "team (one season, sorted)", "color": "raw (hollow) vs adjusted (filled)",
                  "notes": "Size = second-unit minutes per game. Zero line = broke even.", "recommended_default_selection": {"season": LAST, "team": DEF_TEAM}},
           data=rows(TM[["season", "team", "su_min_pg", "su_poss", "su_net", "su_adj"]], nd=1),
           caveats="Second unit = any lineup with 3+ players who did not start that game. Adjusted removes what the 10 players' prior ratings predict (opponent's lineup included).")

# ---------------- 07 bench trios
CB = pd.read_pickle(f"{CACHE}/combos.pkl")
T3 = CB.groupby(["season", "team", "p1", "p2", "p3"]).agg(poss=("poss", "sum"), marg=("marg", "sum"), resid=("resid", "sum")).reset_index()
T3["net"] = T3.marg / T3.poss * 100; T3["adj"] = T3.resid / T3.poss * 100
h = CB.pivot_table(index=["season", "team", "p1", "p2", "p3"], columns="odd", values=["poss", "resid"], aggfunc="sum").dropna()
h = h[(h[("poss", 0)] >= 100) & (h[("poss", 1)] >= 100)]
sh3 = (h[("resid", 0)] / h[("poss", 0)]).corr(h[("resid", 1)] / h[("poss", 1)])
E = T3[T3.poss >= 200].copy(); E["si"] = E.season.map(SEASONS.index)
J = E.merge(E.assign(si=E.si - 1), on=["team", "p1", "p2", "p3", "si"], suffixes=("", "_n"))
r3 = J.adj.corr(J.adj_n); r3raw = J.net.corr(J.net_n)
# shrink: reliability-based K: var_true/(var_true+noise/poss)
noise = (E.resid / E.poss * 100).var() - 0  # placeholder
Kk = 2000
E["shrunk"] = E.adj * E.poss / (E.poss + Kk)
top = E.sort_values("shrunk", ascending=False).groupby("season").head(15)
bot = E.sort_values("shrunk").groupby("season").head(5)
write_idea(7, "bench_trios", title="Best and worst bench trios",
           perspective="coach", audience_question="Which three-man bench groups should we keep together?",
           one_sentence="Three bench players who shared the floor 200+ possessions, ranked by adjusted margin shrunk toward zero for small samples.",
           label="don't use", why_label=f"Trio results barely repeat: odd vs even games r={sh3:.2f}, same trio next season r={r3:.2f} adjusted ({r3raw:.2f} raw, {len(J)} pairs). The ranking is mostly luck; individual ratings already carry the signal.",
           chart={"type": "table", "x": "trio", "y": "shrunk adjusted margin per 100", "color": "sign", "notes": "Only if shown at all: show with a 'mostly luck' warning.",
                  "recommended_default_selection": {"season": LAST}},
           data=rows(pd.concat([top, bot])[["season", "team", "p1", "p2", "p3", "poss", "net", "adj", "shrunk"]], nd=1),
           caveats=f"Shrinkage: adj x poss/(poss+{Kk}). 2-man pairs were tested earlier and also do not repeat (r=0.005).")
