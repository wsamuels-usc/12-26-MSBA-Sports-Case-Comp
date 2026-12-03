# Reproduce the results

Everything in `dashboard/`, `lab/` and `results/` is rebuilt from the organizers' play-by-play by the scripts in
[`pipeline/`](../pipeline/). The raw season CSVs (~2.5 GB) and the generated SQLite database (3.8 GB) are not in the
repo because they are too large for GitHub; every script reads and writes inside a working folder named by `BENCH_WORK`.

## 1. Core pipeline (possessions, impact model, coach trust, playoffs, chart lab, role tags)

Requirements: Python 3.10+ and the packages in [`requirements.txt`](../requirements.txt) (`pip install -r requirements.txt`). About 10 GB free disk and 4 GB RAM. Total run time ≈ 30–45 minutes.

The raw competition CSVs (`20XX-20YY_combined_stats.csv`, ~2.5 GB) and the generated database (3.8 GB) are **not** in the repo — they're too large for GitHub. Put the CSVs in a working folder and point `BENCH_WORK` at it:

```bash
export BENCH_WORK=/path/to/work          # contains the season CSVs
export CODE=/path/to/repo/pipeline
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
# 10b. Playoff minutes for every player-season, traded players credited to their final team (reads staging2/; writes staging2/playoffs.json)
python3 $CODE/playoffs/build_playoffs_all.py
# 12. Coach mode data
python3 $CODE/build_coach.py
# 13. Garbage-time-free impact for the toggle (needs scripts/rapm_multi.py from step 4: BENCH_SCRIPTS=$CODE/core)
BENCH_SCRIPTS=$CODE/core python3 $CODE/gt/gt_ratings.py && python3 $CODE/gt/add_gt.py
```

Steps 1–7 were run end to end. Steps 8–10 were run in the original workspace; paths were made configurable afterwards (`BENCH_WORK`), so treat them as documented but less battle-tested.

## 2. LBV pipeline (headline metric; run after steps 1–3 and 7 above)

```bash
export BENCH_WORK=/path/to/work   # same working folder as in section 1; needs out/nba_pbp_2014_2026.db and seasons/*.pkl
cd pipeline/lbv && for s in 01_possessions 02_wp_leverage 03_rapm 03b_bootstrap 04_slices 05_lbv_outputs 06_compare_will; do python3 $s.py; done
python3 ../tags/build_tags.py && python3 ../lbvdash/build_lbv_dash.py   # writes the dashboard JSON files
# build_lbv_dash.py also reads the coach-trust table (step 7, staging/data.json) and the usual-fives file (step 12, staging/coach.json)
```
Results and validation (win-probability Brier score and calibration, leverage checks, λ cross-validation, replacement level, split-half r and k per situation, comparison with Will's 2023-24 build) are in [`results/lbv/`](../results/lbv/) and [`METHODS_LBV.md`](METHODS_LBV.md). Script-by-script detail:
[`pipeline/lbv/README.md`](../pipeline/lbv/README.md).

## Data notes

- Regular season = `game_id` starting with `002` (includes In-Season Tournament games); `004` playoffs, `005` play-in, `006` IST final. 2019-20 to 2022-23 label play-in games "Regular Season" in `data_set`, so the code uses the ID prefix.
- 2019-20 and 2020-21 were shortened seasons with weaker home-court effects.
- Possessions are derived from events for 2014-15 to 2024-25 (≈1.5% under official pace) and from `team_possession` for 2025-26.
- Score states (clutch / close / competitive / blowout) are taken at the **start** of a stint; grouping by the current score is biased because a run itself changes the state.
