"""Role ideas 31-37 from the event table (bench games only)."""
import os
import sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labcommon import *
LAST = SEASONS[-1]
PS = pd.read_pickle(f"{W}/analyst/cache/ps.pkl")
prof = []
for s in SEASONS:
    pg = pd.read_pickle(f"{W}/analyst/cache/pg_{s}.pkl")
    b = pg[~pg.starter][["player", "game_id", "dur"]]
    r = pd.read_pickle(f"{CACHE}/role_pg_{s}.pkl")
    x = b.merge(r, on=["player", "game_id"], how="left").fillna(0)
    a = x.groupby("player").sum(numeric_only=True); a["season"] = s; prof.append(a.reset_index())
P = pd.concat(prof, ignore_index=True)
P["min"] = P.dur / 60; P = P[P["min"] >= 500].copy()
P["pts"] = P.spts + P.ftm
f36 = 36 / P["min"]
P["pts36"] = P.pts * f36; P["fga36"] = P.fga * f36; P["ast36"] = P.ast * f36; P["tov36"] = P.tov * f36; P["fd36"] = P.fd * f36
P["three_pct_of_fga"] = P.a3 / P.fga * 100; P["rim_pct_of_fga"] = P.arim / P.fga * 100; P["mid_pct_of_fga"] = P.amid / P.fga * 100
P["ft_rate"] = P.fta / P.fga * 100
P["ts"] = P.pts / (2 * (P.fga + 0.44 * P.fta)) * 100
P["assisted_pct"] = P.astm / P.fgm * 100; P["self_created_pct"] = 100 - P.assisted_pct
P["three_made_pct"] = P.m3 / P.a3.where(P.a3 >= 50) * 100
P = P.merge(PS[["player", "season", "team_main", "rating", "rating_sd", "crunch_share", "resid_all", "poss_all"]], on=["player", "season"], how="left").rename(columns={"team_main": "team"})
STATS = ["pts36", "fga36", "three_pct_of_fga", "rim_pct_of_fga", "mid_pct_of_fga", "ft_rate", "ts", "self_created_pct", "ast36", "tov36", "fd36", "three_made_pct"]
rep = {c: yoy(P, c)[0] for c in STATS}
_, _, J = yoy(P, "rating")
nx = P[["player", "season", "resid_all", "poss_all"]].copy(); nx["si"] = nx.season.map(SEASONS.index) - 1
Pn = P.assign(si=P.season.map(SEASONS.index)).merge(nx[["player", "si", "resid_all", "poss_all"]], on=["player", "si"], suffixes=("", "_next"))
trk = {c: (P[c].corr(P.rating), Pn[c].corr(Pn.resid_all_next)) for c in STATS}
print({k: round(v, 2) for k, v in rep.items()}); print({k: tuple(round(z, 2) for z in v) for k, v in trk.items()})
for c in STATS + ["min"]: P[c] = P[c].round(1)
P.to_pickle(f"{CACHE}/role_profile.pkl")
base_cols = ["season", "team", "player", "min"]

write_idea(31, "shot_diet", title="Where his shots come from",
           perspective="role", audience_question="What kind of shooter is he off the bench: rim, midrange, or threes?",
           one_sentence="Each bench player's shot attempts split into at the rim (4 ft or closer), midrange, and three, plus free-throw trips per shot.",
           label="holds up", why_label=f"Shot diet is one of the most stable things a player does: three share repeats r={rep['three_pct_of_fga']:.2f}, rim share r={rep['rim_pct_of_fga']:.2f}, midrange r={rep['mid_pct_of_fga']:.2f}. Describes role, not value.",
           chart={"type": "stacked_bar", "x": "% of field-goal attempts", "y": "player (one team-season)", "color": "rim / mid / three",
                  "notes": "Free-throw rate as a small number at the bar end. Add league bench average bar.", "recommended_default_selection": {"season": LAST, "team": "MIN"}},
           data=rows(P[base_cols + ["rim_pct_of_fga", "mid_pct_of_fga", "three_pct_of_fga", "ft_rate", "fga36"]], nd=1),
           caveats="Bench games only; 500+ bench minutes. Three = description contains '3PT'. Rim = 2-point attempt with listed distance <= 4 ft.")

write_idea(32, "self_created", title="Creates his own shot or finishes others'",
           perspective="role", audience_question="Does he create offense or need someone to set him up?",
           one_sentence="Share of his made baskets that were NOT assisted, against his scoring volume: top-right are bench creators, bottom-left are finishers and spot-up players.",
           label="holds up", why_label=f"Self-created share repeats r={rep['self_created_pct']:.2f}, scoring volume r={rep['pts36']:.2f}. Role description, not a value claim (self-created share vs impact r={trk['self_created_pct'][0]:.2f}).",
           chart={"type": "scatter", "x": "pts36 (points per 36 bench minutes)", "y": "self_created_pct (% of makes unassisted)", "color": "highlight selected team",
                  "notes": "Tooltip assists per 36.", "recommended_default_selection": {"season": LAST, "team": "MIN"}},
           data=rows(P[base_cols + ["pts36", "self_created_pct", "ast36"]], nd=1), caveats="Assisted = the made shot lists an assister.")

write_idea(33, "scoring_efficiency", title="Scoring volume vs efficiency",
           perspective="role", audience_question="Is his scoring efficient or empty calories?",
           one_sentence="True shooting % (points per shot, counting threes and free throws) against points per 36 bench minutes; league bench average lines split the four quadrants.",
           label="holds up", why_label=f"True shooting repeats r={rep['ts']:.2f}; volume r={rep['pts36']:.2f}. 3-point % alone is much less stable (r={rep['three_made_pct']:.2f}), so use TS.",
           chart={"type": "scatter", "x": "pts36", "y": "ts (%)", "color": "highlight selected team", "notes": "Median lines per season.",
                  "recommended_default_selection": {"season": LAST, "team": "MIN"}},
           data=rows(P[base_cols + ["pts36", "ts", "fga36"]], nd=1), caveats="TS% = points / (2 x (FGA + 0.44 x FTA)). Bench games only.")

write_idea(34, "turnovers_fouls_drawn", title="Ball security and pressure on the rim",
           perspective="role", audience_question="Does he cough it up, and does he get to the line?",
           one_sentence="Turnovers per 36 bench minutes against fouls drawn per 36; the best bench guards draw more fouls than they commit turnovers.",
           label="holds up", why_label=f"Both are stable: turnovers per 36 repeat r={rep['tov36']:.2f}, fouls drawn per 36 r={rep['fd36']:.2f}.",
           chart={"type": "scatter", "x": "tov36", "y": "fd36", "color": "highlight selected team", "notes": "Diagonal y=x line.", "recommended_default_selection": {"season": LAST, "team": "MIN"}},
           data=rows(P[base_cols + ["tov36", "fd36", "ast36"]], nd=1),
           caveats="Fouls drawn = personal/shooting/loose-ball fouls where he is listed as the fouled player (offensive and technical fouls excluded).")

# percentiles for compare card
pct = P.copy()
for c in STATS + ["rating", "crunch_share"]:
    pct[c + "_p"] = pct.groupby("season")[c].rank(pct=True).mul(100).round(0).astype("Int64").astype(object).where(lambda z: z.notna(), None)
cmp_cols = base_cols + ["rating", "crunch_share", "pts36", "ts", "three_pct_of_fga", "rim_pct_of_fga", "self_created_pct", "ast36", "tov36", "fd36"]
pcols = [c + "_p" for c in cmp_cols[4:]]
write_idea(35, "player_compare", title="Compare bench players side by side",
           perspective="role", audience_question="How do these two or three bench options actually differ?",
           one_sentence="Side-by-side profile of 2-3 bench players: impact, coach trust, and role stats, each with its percentile among that season's bench players.",
           label="holds up", why_label="Every row uses stats that repeat year to year (role stats r=0.5-0.9; coach trust 0.53) plus the dashboard's rating with its uncertainty.",
           chart={"type": "table", "x": "players (columns)", "y": "stats (rows)", "color": "percentile bar in each cell",
                  "notes": "Value plus percentile pill (0-100). Allow picking players from any season.", "recommended_default_selection": {"season": LAST, "players": ["Naz Reid", "Malik Monk", "Payton Pritchard"]}},
           data=rows(pct[cmp_cols + pcols], nd=1), caveats="Percentiles among bench players with 500+ bench minutes that season.")

# similar players: standardized features, nearest 5 across all seasons
F = ["rating", "crunch_share", "pts36", "ts", "three_pct_of_fga", "rim_pct_of_fga", "self_created_pct", "ast36", "tov36", "fd36"]
Z = P.dropna(subset=F).reset_index(drop=True)
X = ((Z[F] - Z[F].mean()) / Z[F].std()).values
Xw = X * np.array([1.5, 1, 1, 1, 1, 1, 1, 1, 0.7, 0.7])
sims = []
q = Z.index[Z.season.isin(SEASONS[-3:])]
for i in q:
    dd = np.sqrt(((Xw - Xw[i]) ** 2).sum(1)); dd[Z.player.values == Z.player[i]] = np.inf
    nn = np.argsort(dd)[:5]
    sims.append([Z.season[i], Z.team[i], Z.player[i], [[Z.player[j], Z.season[j], round(float(dd[j]), 2), round(float(Z.rating[j]), 1)] for j in nn]])
nxt = Z.assign(si=Z.season.map(SEASONS.index))
write_idea(36, "similar_players", title="Bench players most like him",
           perspective="gm", audience_question="Who else has played this bench role, and how did they rate?",
           one_sentence="For each recent bench player, the five most similar bench player-seasons since 2014 on impact, coach trust, scoring, efficiency, shot diet, creation, and ball security.",
           label="descriptive", why_label="A comp list for scouting conversations; the features are stable, but 'similar' is a judgment call (weights shown in caveats). Not a prediction.",
           chart={"type": "table", "x": "comp player (season)", "y": "distance (lower = more similar)", "color": "comp's rating",
                  "notes": "Pick a player (last 3 seasons); show 5 comps with their rating.", "recommended_default_selection": {"season": LAST, "player": "Naz Reid"}},
           data={"cols": ["season", "team", "player", "comps[player, season, distance, rating]"], "rows": sims},
           caveats="Features standardized; impact weighted 1.5x, turnovers and fouls drawn 0.7x. Same player's other seasons excluded.")

T = pd.DataFrame([{"stat": c, "repeat_r": round(rep[c], 2), "r_with_impact_same_season": round(trk[c][0], 2), "r_with_next_season_impact": round(trk[c][1], 2)} for c in STATS])
write_idea(37, "role_stats_vs_impact", title="Which box-score habits track impact",
           perspective="exec", audience_question="Which bench-player traits actually line up with helping the team?",
           one_sentence="Role stats are very stable year to year (most r=0.7-0.9) but almost unrelated to impact (every |r| <= 0.18; true shooting is the strongest): a bench player's box-score style tells you how he plays, not whether he helps.",
           label="descriptive", why_label=f"Correlations over {len(P)} bench player-seasons. Strongest same-season link: {T.loc[T.r_with_impact_same_season.abs().idxmax(),'stat']} (r={T.r_with_impact_same_season.abs().max():.2f}).",
           chart={"type": "bar", "x": "correlation", "y": "stat", "color": "repeat_r (stability) vs r_with_impact", "notes": "Grouped bars or dot pairs per stat.", "recommended_default_selection": {}},
           data=rows(T, nd=2), caveats="Correlation, not cause. Impact = recent-level rating; next-season impact = lineup-adjusted margin next season.")

# ---------- 38 league trend in bench style
LT = P.groupby("season").apply(lambda x: pd.Series({"three_pct_of_fga": x.a3.sum() / x.fga.sum() * 100, "rim_pct_of_fga": x.arim.sum() / x.fga.sum() * 100,
     "mid_pct_of_fga": x.amid.sum() / x.fga.sum() * 100, "ts": x.pts.sum() / (2 * (x.fga.sum() + 0.44 * x.fta.sum())) * 100,
     "self_created_pct": 100 - x.astm.sum() / x.fgm.sum() * 100}), include_groups=False).round(1).reset_index()
a, z = LT.iloc[0], LT.iloc[-1]
write_idea(38, "league_bench_style_trend", title="How bench scoring has changed since 2014",
           perspective="exec", audience_question="What does a modern bench player's offense look like versus 2014?",
           one_sentence=f"Bench players took {a.three_pct_of_fga:.0f}% of their shots from three in 2014-15 and {z.three_pct_of_fga:.0f}% in 2025-26; midrange fell from {a.mid_pct_of_fga:.0f}% to {z.mid_pct_of_fga:.0f}%, true shooting rose from {a.ts:.1f}% to {z.ts:.1f}%, and fewer baskets are self-created ({a.self_created_pct:.0f}% to {z.self_created_pct:.0f}%).",
           label="descriptive", why_label="League totals over every bench game with a 500+ bench-minute player; facts.",
           chart={"type": "line", "x": "season", "y": "percent", "color": "three / rim / mid share; TS% on second panel", "notes": "small_multiples also works.", "recommended_default_selection": {}},
           data=rows(LT, nd=1), caveats="Bench players with 500+ bench minutes that season; bench games only.")
