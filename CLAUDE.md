# CLAUDE.md — Sixth Man Advantage (USC Sports Data Analytics Case Competition)

Read this first every session. The build plan and feature list are in `SPEC.md`.

## Project
- Internal USC MSBA selection round. Prompt: an interactive tool for coaches/GMs to evaluate the
  **true effectiveness, situational impact, and strategic value of bench players**.
- **Hard deadline: Thursday Dec 3, 2026, 12:00 noon PT.** Repo commits lock then; the deck is due at the same time.
- Deliverables: (A) a live hosted dashboard, (B) a documented GitHub repo (pipeline, dependencies, methodology),
  (C) a 5–6 minute pitch plus Q&A.
- Judging: Contextual rigor 35% · Visual clarity/focus 30% · Actionability 20% · Technical rigor/defense 15%.
- Design principle from the prompt: **"one sharp thing."** One headline metric/view. Don't overcrowd the dashboard.
- Box-score summaries (points, rebounds, raw +/-) count as inadequate. Every metric needs game context.

## Data rules
- Use **only the play-by-play files the organizers provided** (seasons since 2002; multi-season use confirmed allowed).
  No scraping, no external databases, no external player ratings (DARKO, BPM, salaries, positions, heights).
- Working seasons are set in `src/config.py`: **2014-15 through 2025-26**. Build and validate on **2023-24 first**.
  All league-relative metrics are computed within each season. See SPEC.md section 6.6.
- Raw files are ~300 MB per season as CSV, stored compressed as **`.csv.gz` (~30 MB each)**; the pipeline reads `.csv.gz` directly.
  They live in `data/raw/` and are **gitignored** (GitHub blocks files over 100 MB).
  Commit only the small processed tables in `data/processed/` plus the code that rebuilds them.

## Raw data format (from profiling the 2025-26 file; re-check every other season)
Specific counts and values below (e.g. 7 games missing zeros, the DRtg sanity values) are from 2025-26.
For other seasons, check that results are plausible rather than matching these exact numbers.
- One row per event, 53 columns, about 762k rows per season. Most columns are sparse on purpose (event-specific).
- Lineups: `a1..a5` = away players on court, `h1..h5` = home players on court (**names only**).
- `player` is stored as `"<id>/<name>"`, e.g. `1630578/Alperen Sengun`. Split it into `player_id` and `player_name`.
  `assist`, `steal`, `block`, `entered`, `left` hold names only.
- `event_type`: shot, free throw, rebound, turnover, foul, substitution, steal, block, timeout, violation,
  technical foul, jump ball, heave, ejection, start of period, end of period, end of game.
- Shots: `result` (made/missed), `type`, `points`, `shot_distance`, `original_x/y`, `area`, `area_detail`.
- Free throws: `num` / `outof` (e.g. 2 of 2), `result`.
- Rebounds: `type` offensive/defensive. `player` null = **team rebound** (many offensive team rebounds are
  dead-ball rebounds after a missed non-final FT; don't count those as real offensive rebounds).
- Time: `elapsed` and `remaining_time` are `H:MM:SS` strings within the period. Periods 1–4 are 720 s; OT (5+) is 300 s.
- `team_possession` exists and can help with possession logic, but validate it.
- `away_score` / `home_score` are running totals.

## Known quirks and required fixes
1. **game_id missing leading zeros** in some games (7 games in 2025-26): normalize with `str.zfill(10)`.
   The same games use `M/D/YYYY` dates, so parse dates with `format="mixed"`.
2. **Get the phase from the game_id prefix, not the `data_set` label**: `002` regular season, `004` playoffs,
   `005` play-in, `006` NBA Cup final. Cup group/knockout games are labeled "In-Season Tournament"
   but are `002` regular-season games that count.
3. **Null lineup slots appear only on substitution rows** (~111k rows). These are zero-duration
   in-between states. Exclude them from on-court calculations and don't impute them.
4. **Repeated `play_id`s are not duplicates** (several subs on one whistle). Never dedupe on play_id.
5. **Ordering:** rows are contiguous per game and nearly time-ordered (1 bad row in 2025-26, game 0022500449).
   Stable-sort by game, period, elapsed, then original row index.
6. `player == "undefined"` = team technicals/ejections. Treat them as team events.
7. Player names map 1:1 to IDs within 2025-26, but **always key on player_id**. Build a name→id map
   per season (names can collide across seasons). Lineup names must map through that season's map.
8. Players traded mid-season (72 in 2025-26): compute roles per **player-team-season**.
9. Free throws after a substitution: credit FT points to the lineup on court **at the time of the foul**.

## Core definitions
- **Starter (per game)** = in the period-1 "start of period" lineup. Every player-game gets a `started` flag.
- **Bench-eligible player (per player-team-season, regular season)**: ≥50% of games off the bench,
  ≥40 GP, ≥15 MPG. Defaults stay configurable (dashboard slider). Bench players' metrics use
  **only the games they came off the bench**.
- **Starters stay in the data as the comparison baseline**, never as candidates.
  Naive bench-vs-starter comparisons are biased: in 2025-26, bench players faced 2.41 opposing starters
  on average vs. 3.53 for starters, and only 24% of bench minutes came against 4+ opposing starters (vs. 55%).
  **Every bench-vs-starter comparison must be opponent-adjusted or context-matched.**
- **Possessions**: count possession endings (made FG, turnover, made final FT of a trip,
  opponent defensive rebound, end of period). Cross-check against
  FGA + 0.44·FTA − player OREB + TOV (≈102 per team-game in 2025-26; the two agreed at r≈0.93).
- **Ratings**: ORtg / DRtg = points per 100 possessions, at the team, lineup, and on-court player level.
- **Clutch** = last 5:00 of the 4th quarter or OT with margin ≤5.
- **Leverage** comes from our own win-probability model (see SPEC). No external WP models.

## Validation checks (must pass before building on a table)
- Each team's minutes in each game sum to 240 (+25 per OT). In 2025-26, on-court time covered 100% of game time.
- Points scored per game from events = final score.
- Possessions per team-game ≈ 95–110, and the formula and event counts agree.
- 2025-26 team DRtg ranking sanity check (other seasons: check plausibility only) (formula method): OKC 104.8, DET 106.6, SAS 108.5, BOS 109.7 at the top;
  WAS 119.6, UTA 119.3, SAC 118.0 at the bottom.
- Regular-season game counts: 1,230 per season.

## Out of scope (don't build these)
- DARKO or Kalman-filter projections, BPM/VORP from box-score formulas, and any tracking-based stats
  (defended FG%, potential assists, deflections, on-ball %, loose balls, Synergy play types).
- More than ~10 metrics on the main view.

## Conventions
- Python 3.11+, pandas, numpy, scikit-learn, pyarrow; app framework: **Streamlit** (default unless the team changes it).
- Keep the repo **outside iCloud** (e.g. `~/Projects/`). iCloud can make files online-only, which breaks the pipeline.
- Layout:
  ```
  data/raw/          # gitignored raw CSVs
  data/processed/    # small parquet outputs committed (player_games, stints, possessions, ratings, metrics)
  src/               # clean.py, possessions.py, stints.py, wp_model.py, rapm.py, metrics.py, pipeline.py
  app/app.py         # dashboard
  tests/             # validation checks above
  docs/              # methodology.md, reference/ (databallr screenshot)
  ```
- Pipeline entry point: `python -m src.pipeline` (seasons come from `src/config.py`)
- Run the app: `streamlit run app/app.py`
- Build in phases (SPEC.md). Run the validation checks after each phase before moving on.
- Run Python that reads raw files without executing anything from `data/`.
- Keep functions documented. The judges grade code quality, and we have to defend every method in Q&A.