"""Write proposal JSONs for the dashboard designer."""
import sys, json, math, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import *
phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
r1 = lambda x: None if pd.isna(x) else round(float(x), 1)
r2 = lambda x: None if pd.isna(x) else round(float(x), 2)

# ---------- 1. Playoff minutes check
X = pd.read_pickle(f"{W}/analyst/cache/playoff_x.pkl"); RP = json.load(open(f"{W}/analyst/res_playoffs.json")); BT = json.load(open(f"{W}/analyst/res_playoffs_boot.json"))
R = X[(X.role == "bench") & (X.min_all >= 500) & X.crunch_share.notna()].copy()
cuts = R.crunch_share.quantile([1 / 3, 2 / 3]).values
R["trust_tier"] = np.where(R.crunch_share < cuts[0], "low", np.where(R.crunch_share < cuts[1], "mid", "high"))
rows = [{"player": p.player, "season": p.season, "team": p.team_last, "coach_trust_crunch_share": r1(p.crunch_share), "trust_tier": p.trust_tier,
         "rs_minutes_per_game": r1(p.rs_mpg), "playoff_minutes_per_game": r1(p.po_mpg), "playoff_minutes_kept_pct": r1(min(p.retention, 2.5) * 100),
         "dropped_from_rotation": bool(p.po_mpg < 5), "rating": r2(p.rating), "chance_helps": r2(phi(p.rating / p.rating_sd)),
         "team_playoff_games": int(p.team_po_games)} for p in R.itertuples()]
tiers = R.groupby("trust_tier").agg(players=("player", "size"), median_minutes_kept_pct=("retention", lambda x: round(float(x.clip(0, 2.5).median() * 100), 1)),
                                    dropped_pct=("po_mpg", lambda x: round(float((x < 5).mean() * 100), 1))).reindex(["low", "mid", "high"]).reset_index()
p1 = {"title": "Will he play in the playoffs? Coach trust predicts who keeps his minutes",
      "one_sentence": "Bench players their coach rarely uses in close fourth quarters lose most of their minutes in the playoffs, while trusted ones keep them.",
      "decision": "GM/exec: before paying or trading for a bench player as a playoff piece, check whether his coach already trusts him late in close games; coach: plan the playoff rotation.",
      "evidence": {"bench_players_on_playoff_teams": len(R), "share_dropped_from_rotation_pct": round(float((R.po_mpg < 5).mean() * 100), 1),
                   "by_trust_tier": tiers.to_dict("records"), "trust_tier_cutoffs_crunch_share": [round(float(c), 1) for c in cuts],
                   "minutes_kept_repeats_year_to_year_r": RP["retention"]["yoy_r"], "corr_minutes_kept_with_coach_trust": RP["retention"]["corr"]["crunch_share"],
                   "corr_minutes_kept_with_rating": RP["retention"]["corr"]["rating"],
                   "rating_carries_into_playoffs_slope": RP["translation"][0]["slope_playoff_on_rating"], "slope_ci90": BT["bench"]["slope_ci90"],
                   "note": "For bench players who do play, their regular-season rating carries into the playoffs about as well as into the next season (slope 0.86, CI 0.46-1.23); 'playoff riser' is not a repeatable trait (r=-0.07)."},
      "chart": {"type": "scatter", "x": "coach_trust_crunch_share", "y": "playoff_minutes_kept_pct",
                "encodings": {"color": "dropped_from_rotation", "tooltip": ["player", "team", "season", "rs_minutes_per_game", "playoff_minutes_per_game", "chance_helps"],
                              "filter": "season (default latest)", "reference": "horizontal line at 100% (kept all minutes); tier medians from evidence.by_trust_tier as a step/band"},
                "how_to_use": "Pick a team and season; dots low and left are regular-season-only bench pieces."},
      "data": rows}
json.dump(p1, open(f"{W}/analyst/proposal_1_playoff_minutes.json", "w"), separators=(",", ":"))

# ---------- 2. Team bench vs starters
T = pd.read_pickle(f"{W}/analyst/cache/team_bench.pkl"); TB = json.load(open(f"{W}/analyst/res_team_bench.json"))
T["bench_vs_avg"] = T.bench_cur - T.groupby("season").bench_cur.transform("mean"); T["start_vs_avg"] = T.start_cur - T.groupby("season").start_cur.transform("mean")
WPP = TB["wins_per_point_margin"]
rows = [{"team": t.team, "season": t.season, "starters_pts_per_game_vs_avg": r2(t.start_vs_avg), "bench_pts_per_game_vs_avg": r2(t.bench_vs_avg),
         "bench_wins_vs_avg": r1(t.bench_vs_avg * WPP), "bench_minutes_share_pct": r1(t.bench_min_share * 100), "win_pct": round(float(t.win_pct), 3),
         "point_margin": r1(t.margin)} for t in T.itertuples()]
p2 = {"title": "Where is the team's gap: starters or bench?",
      "one_sentence": "Each dot is a team: how many points per game its starters and its bench add compared with an average unit, so you can see which one is holding the team back.",
      "decision": "Exec/GM: decide whether the next dollar goes to the bench or the starting five; a point of bench quality is worth about as much as a point of starter quality.",
      "evidence": {"preseason_ratings_predict_margin": TB["margin_pre"], "in_season": TB["margin_cur"], "wins_per_point_of_margin": WPP,
                   "spread_sd_pts_per_game": TB["sd"], "team_bench_strength_repeats_r": TB["yoy"]["bench"], "corr_starters_bench_preseason": TB["corr_start_bench_pre"],
                   "note": "Using ratings known before the season, bench strength adds explained variance beyond starters (R2 0.555 -> 0.593); coefficient per point 0.86 (se 0.15) vs 0.97 for starters, i.e. roughly equal. Bench spread is about one third of starters' (SD 1.2 vs 3.5 pts/game), so the bench swings roughly +/-3 wins for a typical team, +/-6 at the extremes."},
      "chart": {"type": "scatter", "x": "starters_pts_per_game_vs_avg", "y": "bench_pts_per_game_vs_avg",
                "encodings": {"color": "win_pct", "label": "team", "filter": "season (default latest)", "reference": "zero lines on both axes make four quadrants",
                              "tooltip": ["bench_wins_vs_avg", "bench_minutes_share_pct", "win_pct"]},
                "how_to_use": "Teams below the horizontal line have a bench that costs them games; the tooltip converts it to wins."},
      "data": rows}
json.dump(p2, open(f"{W}/analyst/proposal_2_team_bench_gap.json", "w"), separators=(",", ":"))

# ---------- 3. Portability
PT = json.load(open(f"{W}/analyst/res_portability.json"))
order = ["bench, same team (baseline)", "promoted, same team", "promoted, new team", "bench, new team"]
tab = {r["group"]: r for r in PT["table"]}
rows = [{"scenario": g, "players": tab[g]["n"], "next_season_impact_minus_rating": tab[g]["avg_next_minus_rating"], "ci90": tab[g]["gap_ci90"],
         "rating_predicts_next_slope": tab[g]["slope_rating"]} for g in order]
J = pd.read_pickle(f"{W}/analyst/cache/portability_j.pkl")
pl = [{"player": p.player, "season_from": p.season, "season_to": p.season_n, "team_from": p.team_main, "team_to": p.team_main_n, "scenario": p.group,
       "rating": r2(p.rating), "next_season_impact": r1(p.resid_all_n), "raw_bench_net": r1(p.rawnet_bench)} for p in J[J.group != "other"].itertuples()]
p3 = {"title": "Does his number travel? New team vs. same team, bench vs. starting",
      "one_sentence": "A bench player's rating holds up when he is promoted to starter, but players who switch teams do about 0.8 points per 100 possessions worse than their rating the next year.",
      "decision": "GM: when promoting your own bench player, trust the adjusted rating (raw plus-minus drops ~1.6 on promotion, the rating does not); when acquiring one, discount his rating by ~0.75.",
      "evidence": {"groups": rows, "all_team_changers": tab["ALL moved team"], "all_promoted": tab["ALL promoted"], "promoted_raw_vs_adjusted": PT["promoted_raw_vs_adj"],
                   "all_bench_players_mean_gap": 0.02, "bench_movers_minus_bench_stayers": -1.43, "movers_minus_stayers_ci90": [-2.02, -0.81],
                   "caveat": "Who moves is not random (teams let go of players they expect to decline; they promote players they expect to improve), so the gap mixes fit/system loss with selection. No age data in the play-by-play."},
      "chart": {"type": "dot plot with 90% interval", "x": "next_season_impact_minus_rating", "y": "scenario",
                "encodings": {"reference": "vertical line at 0 (= performed exactly as rated)", "label": "players (n)"},
                "how_to_use": "Read the dot for the move you are considering as the adjustment to apply to the player's rating."},
      "data": rows, "player_rows": pl}
json.dump(p3, open(f"{W}/analyst/proposal_3_portability.json", "w"), separators=(",", ":"))
import os
for f in ["proposal_1_playoff_minutes.json", "proposal_2_team_bench_gap.json", "proposal_3_portability.json"]:
    print(f, os.path.getsize(f"{W}/analyst/{f}") // 1024, "KB")
print(tiers)
