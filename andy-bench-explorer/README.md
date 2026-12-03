# Bench Explorer — Leverage-Weighted Bench Value (LBV)

A live dashboard for coaches, GMs and analytics executives that values **bench players** with one headline metric, **LBV (Leverage-Weighted Bench Value)**: points a player added over a replacement-level player in a season, with close late possessions counting more and garbage time almost nothing. Built only from the organizers' NBA play-by-play, 2014-15 to 2025-26.

**Live dashboard (public, no login):** https://yongguan0702.github.io/bench-explorer/  
*Latest version (Dec 3, 2026): LBV headline, situation and opponent-defense filters, Coach tab with positions, lineup balance and chemistry, playoff minutes credited to a traded player's final team, search by first or last name.*  
Also runs as a Streamlit app: `cd dashboard && pip install streamlit && streamlit run streamlit_app.py` (public mirror with the app: https://github.com/yongguan0702/bench-explorer).

Team credits: LBV metric and methodology by Will (see `METHODS_LBV.md`); Coach tab logic adapted from Eric's Sub Advisor; dashboard design, multi-season pipeline, role tags and charts by Andy.

- **Dashboard:** `dashboard/index.html` — three views:
  - **Players:** LBV vs. coach trust (crunch-time share), a bench-vs-starters view, Most / Least value, Underused and Over-trusted lists, and a player profile with LBV range, career chart and role tags.
  - **Compare:** every bench player in a sortable table (value / how he plays / role tags), tag filters, side-by-side comparisons across seasons.
  - **Coach:** pick a moment (24 presets or custom quarter/time/score); get SUB NOW / LEAN SUB / HOLD, the swap, three plain reasons and the change in win chance.
  - Filters on every player view: season, team, bench definition, **situation** (home/away, back-to-back, trailing/leading 10+ in Q1–Q3, clutch any/trailing/leading-tied, high leverage), **opponent defense** (top/middle/bottom 10), and player search.
- **Key finding:** players show **no consistent situation-specific skill** beyond their overall level (split-half r ≈ 0 for clutch, high leverage, home/away, back-to-backs, big leads/deficits). Situation views therefore show value delivered in that situation, not "best in the clutch" rankings.

> Bench player = 50%+ of games off the bench, 40+ games, 15+ minutes a game (Will's definition); bench players are judged on their bench games. Starter = in the first five on the floor that game.

### LBV pipeline (run after the core steps below)
```bash
export BENCH_WORK=/path/to/work   # same working folder as below; needs out/nba_pbp_2014_2026.db and seasons/*.pkl
cd pipeline/lbv && for s in 01_possessions 02_wp_leverage 03_rapm 03b_bootstrap 04_slices 05_lbv_outputs 06_compare_will; do python3 $s.py; done
python3 ../tags/build_tags.py && python3 ../lbvdash/build_lbv_dash.py   # writes the dashboard JSON files
# build_lbv_dash.py also reads the coach-trust table (step 7, staging/data.json) and the usual-fives file (step 12, staging/coach.json)
```
Results and validation (win-probability Brier score and calibration, leverage checks, λ cross-validation, replacement level, split-half r and k per situation, comparison with Will's 2023-24 build) are in `results/lbv/` and `METHODS_LBV.md`.

---
*Earlier analysis that still informs the dashboard (coach trust, playoff rotations, role tags, garbage time, chart lab) is documented below.*

## View it

**Locally:** the pages load their data with `fetch`, so serve the folder instead of opening the file directly.

```bash
cd dashboard && python3 -m http.server 8000   # then open http://localhost:8000
```

**Online:** https://yongguan0702.github.io/bench-explorer/ (GitHub Pages, same files as `dashboard/`). **Streamlit:** `cd dashboard && pip install streamlit && streamlit run streamlit_app.py`.

## What the numbers mean

| Measure | Plain meaning | How it's built |
|---|---|---|
| **Impact** | Points per 100 possessions his team gains with him on the floor vs. an average player, adjusted for teammates and opponents. | Offense/defense regularized adjusted plus-minus (ridge regression over lineup stretches, λ = 3000 chosen by out-of-sample prediction). "Recent level" = this season + the 5 before it, older seasons weighted 0.75× per year back. |
| **Chance he helps** | How sure we are his impact is above average. Colored dots are ≥75% sure either way. | Φ(impact ÷ standard error), using the ridge posterior variance. |
| **Coach trust** | His share of his team's 4th-quarter/OT minutes with the score within 10, in games he came off the bench. | From game-state segments; needs ≥30 team crunch-time minutes. |
| **Points added per game** | Impact turned into points per game at his actual bench minutes. | impact × bench possessions per bench game ÷ 100. |
| **How he plays** (per 36 bench minutes) | Scoring, true shooting, shot diet, self-created makes, assists, turnovers, fouls drawn. Describes *how* he plays, not *whether he helps*. | From the event table, bench games only. |
| **Helps in X of 20** | The 20 dots on a profile: 20 equally likely values of his impact, filled = helps. | Quantiles of Normal(impact, sd). |
| **Wins vs. replacement** | What his bench minutes were worth in wins over a freely available player. | (impact − (−2)) × bench possessions ÷ 100 ÷ 82 × 2.4 wins per point per game. −2 per 100 is the usual replacement convention; our own 11th–15th men rate near −0.3 because the ridge model pulls low-minute players toward average. |
| **Garbage time toggle** | Recompute impact without blowout minutes. | Cleaning the Glass rule: 4th quarter, lead ≥25 (12:00–9:01 left), ≥20 (9:00–6:01), ≥10 (≤6:00), and ≤2 starters on the floor; same model refit (`pipeline/gt/`). |
| **Playoff minutes** | Regular-season → playoff minutes per game; "out" = under 5 a game (benched or injured — the data can't tell). | Playoff segments, same pipeline. |
| **Role tags** | What he brings (e.g. Instant offense, Spot-up shooter, Rim protector, 3-and-D, Glue guy) and what to watch out for (Turnover-prone, Foul-prone, Doesn't space the floor…). Several per player, each with its evidence. | Rule-based percentiles among the same season's bench players with 500+ bench minutes, bench games only. Year-to-year persistence per tag in `results/tag_persistence.csv`; tags kept by <45% of players next season are starred. No matchup data, so defensive tags rest on steals, blocks and lineup-adjusted defense, not on who he guarded. |
| **Coach mode** | For a chosen moment: who to bring in, for whom, and the change in win chance. Starts from the five that team actually had on the floor most often at that moment and score. | Swap value = (in − out) offense/defense impact × possessions in the next 6 min ÷ 100, fed through the season's win-probability model (margin, time left, home edge). "Sure" = Φ(Δ / √(sd_in² + sd_out²)). Fouls, fatigue, positions and matchups are not modeled. |
| **Teams view** | Points per game a team's starters and bench add vs. an average unit. 1 point/game ≈ 2.4 wins. | Minutes × player ratings known before the season. |

## Key findings (details in `METHODS.md` and `results/`)

1. **More seasons matter.** Using 5 prior seasons predicts next-season lineup results 40–65% better than one season; gains level off after ~5.
2. **Coach trust is stable; one season of results is noisy.** Crunch-time share repeats year to year at r = 0.53 vs. 0.27 for one-season impact. With history, the bench players we can call above/below average with 90% confidence go from 23 to 61 of 179 (2023-24).
3. **Trust predicts playoff roles.** 55% of low-trust bench players drop out of the playoff rotation vs. 11% of high-trust ones (players traded mid-season are credited to the team they finished with; `pipeline/playoffs/build_playoffs_all.py`).
4. **Bench quality is worth as much per point as starter quality**, and better benches win more than their starters alone predict.
5. **Not real skills (tested, don't repeat):** "comeback specialist", foul-trouble readiness, holding up vs. starters or with more minutes, playoff risers, bench–starter chemistry, game-to-game consistency.
6. **Roles are stickier than results.** Style tags repeat next season far above chance (Rebounder 82%, Rim finisher 83%, Doesn't space the floor 83%, Spot-up shooter 67%, Instant offense 65%), while combination and accuracy tags vary more (3-and-D 20%, Glue guy 35%).
7. **Garbage time is a bench problem, but it doesn't drive our ratings.** Bench players play 91% of garbage-time minutes (7.4% of all bench minutes vs. 0.4% for starters), yet removing it leaves impact almost unchanged (r = 0.98; 2% of bench players move more than 1 point per 100; no one flips between likely helps and likely hurts), because the model already adjusts for the opposing (also bench-heavy) lineups.
8. **Three-point % is mostly noise for bench players.** Next-season correlation is about 0.2; our data puts the point where 3P% is half skill at about 790 attempts, in line with published research. Shrinking toward average before tagging cuts next-season prediction error by ~20%.
9. **League trend:** coaches have pulled benches out of close 4th quarters (bench share 43.8% → 36.8%, 2014-15 → 2025-26) while the bench's share of all minutes stayed ~38%.

## Repository layout

```
andy-bench-explorer/
├── dashboard/   index.html + data.json, playoffs.json, teams.json, compare.json, tags.json, coach.json
├── lab/         index.html + ideas_index.json + ideas/*.json (38 ideas)
├── pipeline/
│   ├── core/       clean_csv, build_combined, season_pipeline, rapm_multi, metric_lab, confidence, build_explorer_data
│   ├── analyst/    playoffs, team bench, portability and rejected-idea tests (+ proposals)
│   ├── lab/        Chart-lab idea builders
│   ├── build_coach.py  rosters, ratings and usual fives by moment → dashboard/coach.json
│   ├── gt/         gt_ratings.py (impact without garbage time) + add_gt.py (adds it to data.json)
│   ├── tags/       extract_def.py (steals/blocks/rebounds/fouls in bench games) + build_tags.py (role tags → dashboard/tags.json)
│   └── build_dashboard_data.py   rebuilds playoffs.json, teams.json, compare.json
├── results/     small result tables (history-window test, stability, confidence, bench metrics by season, analyst results)
├── METHODS.md
└── requirements.txt
```

## Reproduce it

Requirements: Python 3.10+, `pandas`, `numpy` (`pip install -r requirements.txt`). About 10 GB free disk and 4 GB RAM. Total run time ≈ 30–45 minutes.

The raw competition CSVs (`20XX-20YY_combined_stats.csv`, ~2.5 GB) and the generated database (3.8 GB) are **not** in the repo — they're too large for GitHub. Put the CSVs in a working folder and point `BENCH_WORK` at it:

```bash
export BENCH_WORK=/path/to/work          # contains the season CSVs
export CODE=/path/to/andy-bench-explorer/pipeline
cd "$BENCH_WORK" && mkdir -p clean seasons out analyst/cache analyst/playoff_seasons lab/ideas lab/cache

# 1. Repair CSVs (402 rows in 2016-17 have an unquoted comma in the description)
python3 $CODE/core/clean_csv.py . clean
# 2. (optional) one SQLite database of all 12 seasons, 7.33M rows — needed by the role-stat ideas
python3 $CODE/core/build_combined.py clean out/nba_pbp_2014_2026.db
# 3. Per-season regular-season pipeline: possessions, win probability, game-state segments
for y in 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025; do
  python3 $CODE/core/season_pipeline.py clean/$y-$((y+1))_combined_stats.csv seasons/$y.pkl; done
# 4. Impact model + history-window test;  5. bench metrics + stability;  6. confidence with history
python3 $CODE/core/rapm_multi.py seasons out
python3 $CODE/core/metric_lab.py seasons out/ratings.pkl out
python3 $CODE/core/confidence.py
# 7. Players-view data
python3 $CODE/core/build_explorer_data.py && cp out/explorer_data.json <dashboard>/data.json   # then slim to the dashboard's columns
# 8. Analyst tests (playoffs, team bench, portability, rejected ideas)
bash $CODE/analyst/run_playoffs.sh
for s in rs_build po_build player_seasons idea_playoffs idea_playoffs_boot idea_team_bench idea_portability idea_splits idea_pairs make_proposals; do python3 $CODE/analyst/$s.py; done
# 9. Chart-lab ideas
for s in seg_extract role_extract ideas_coach ideas_extra ideas_exec ideas_gm ideas_game ideas_role make_index; do python3 $CODE/lab/$s.py; done
# 10. Dashboard extras
python3 $CODE/build_dashboard_data.py <dashboard folder>
# 11. Role tags (needs step 2's database and step 9's role_extract cache; writes staging/tags.json)
python3 $CODE/tags/extract_def.py && python3 $CODE/tags/build_tags.py
# 12. Coach mode data
python3 $CODE/build_coach.py
# 13. Garbage-time-free impact for the toggle (needs scripts/rapm_multi.py from step 4: BENCH_SCRIPTS=$CODE/core)
BENCH_SCRIPTS=$CODE/core python3 $CODE/gt/gt_ratings.py && python3 $CODE/gt/add_gt.py
```

Steps 1–7 were run end to end. Steps 8–10 were run in the original workspace; paths were made configurable afterwards (`BENCH_WORK`), so treat them as documented but less battle-tested.

## Data notes

- Regular season = `game_id` starting with `002` (includes In-Season Tournament games); `004` playoffs, `005` play-in, `006` IST final. 2019-20 to 2022-23 label play-in games "Regular Season" in `data_set`, so the code uses the ID prefix.
- 2019-20 and 2020-21 were shortened seasons with weaker home-court effects.
- Possessions are derived from events for 2014-15 to 2024-25 (≈1.5% under official pace) and from `team_possession` for 2025-26.
- Score states (clutch / close / competitive / blowout) are taken at the **start** of a stint; grouping by the current score is biased because a run itself changes the state.

## Limitations

- Impact uses all minutes (starts included) to separate players from teammates; bench context comes from bench-only usage stats.
- Some team quality still leaks into impact (r ≈ 0.4 with team net rating); a fully within-team version removes it but is much noisier.
- "Recent level" assumes skill carries over between seasons; it lags real breakouts (e.g., Naz Reid 2023-24).
- Only the competition's play-by-play data is used — no ages, contracts or injuries.

## AI use disclosure

This version was built with substantial help from Claude (Anthropic), working as an analysis and design assistant: it wrote and ran the data pipeline, the statistical tests and the dashboard code, under Andy's direction and review. Analytical choices (what to measure, what to drop, the dashboard's focus) were made by Andy with the assistant's input; all numbers come from the scripts in this repository.
