# Bench Explorer — Sixth Man Advantage (Andy's version)

A live dashboard that helps coaches, GMs and analytics executives judge **bench players**: who actually helps his team, whether the coach trusts him late in close games, and how he plays. Built on NBA play-by-play for the 2014-15 to 2025-26 regular seasons (plus playoffs for the playoff-minutes check).

- **Dashboard:** `dashboard/index.html` — three views: **Players** (impact vs. coach trust, player career), **Teams** (is the gap the starters or the bench?), **Compare** (every bench player in a sortable table; pick up to 3 to compare side by side).
- **Chart lab:** `lab/index.html` — 38 chart ideas tested overnight (14 hold up, 16 descriptive, 8 rejected), each with a one-sentence takeaway and evidence.
- **Pipeline:** `pipeline/` — every step from raw CSVs to the dashboard files.

> Bench player = not one of the first five on the floor in that game.

## View it

**Locally:** the pages load their data with `fetch`, so serve the folder instead of opening the file directly.

```bash
cd dashboard && python3 -m http.server 8000   # then open http://localhost:8000
```

**GitHub Pages:** enable Pages for this repo (Settings → Pages → deploy from branch, root). The dashboard is then at
`https://<owner>.github.io/<repo>/andy-bench-explorer/dashboard/` and the lab at `.../andy-bench-explorer/lab/`.

## What the numbers mean

| Measure | Plain meaning | How it's built |
|---|---|---|
| **Impact** | Points per 100 possessions his team gains with him on the floor vs. an average player, adjusted for teammates and opponents. | Offense/defense regularized adjusted plus-minus (ridge regression over lineup stretches, λ = 3000 chosen by out-of-sample prediction). "Recent level" = this season + the 5 before it, older seasons weighted 0.75× per year back. |
| **Chance he helps** | How sure we are his impact is above average. Colored dots are ≥75% sure either way. | Φ(impact ÷ standard error), using the ridge posterior variance. |
| **Coach trust** | His share of his team's 4th-quarter/OT minutes with the score within 10, in games he came off the bench. | From game-state segments; needs ≥30 team crunch-time minutes. |
| **Points added per game** | Impact turned into points per game at his actual bench minutes. | impact × bench possessions per bench game ÷ 100. |
| **How he plays** (per 36 bench minutes) | Scoring, true shooting, shot diet, self-created makes, assists, turnovers, fouls drawn. Describes *how* he plays, not *whether he helps*. | From the event table, bench games only. |
| **Playoff minutes** | Regular-season → playoff minutes per game; "out" = under 5 a game (benched or injured — the data can't tell). | Playoff segments, same pipeline. |
| **Teams view** | Points per game a team's starters and bench add vs. an average unit. 1 point/game ≈ 2.4 wins. | Minutes × player ratings known before the season. |

## Key findings (details in `METHODS.md` and `results/`)

1. **More seasons matter.** Using 5 prior seasons predicts next-season lineup results 40–65% better than one season; gains level off after ~5.
2. **Coach trust is stable; one season of results is noisy.** Crunch-time share repeats year to year at r = 0.53 vs. 0.27 for one-season impact. With history, the bench players we can call above/below average with 90% confidence go from 23 to 61 of 179 (2023-24).
3. **Trust predicts playoff roles.** 56% of low-trust bench players drop out of the playoff rotation vs. 14% of high-trust ones.
4. **Bench quality is worth as much per point as starter quality**, and better benches win more than their starters alone predict.
5. **Not real skills (tested, don't repeat):** "comeback specialist", foul-trouble readiness, holding up vs. starters or with more minutes, playoff risers, bench–starter chemistry, game-to-game consistency.
6. **League trend:** coaches have pulled benches out of close 4th quarters (bench share 43.8% → 36.8%, 2014-15 → 2025-26) while the bench's share of all minutes stayed ~38%.

## Repository layout

```
andy-bench-explorer/
├── dashboard/   index.html + data.json, playoffs.json, teams.json, compare.json
├── lab/         index.html + ideas_index.json + ideas/*.json (38 ideas)
├── pipeline/
│   ├── core/       clean_csv, build_combined, season_pipeline, rapm_multi, metric_lab, confidence, build_explorer_data
│   ├── analyst/    playoffs, team bench, portability and rejected-idea tests (+ proposals)
│   ├── lab/        Chart-lab idea builders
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
