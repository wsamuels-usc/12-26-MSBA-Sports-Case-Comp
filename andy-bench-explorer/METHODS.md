# Methods and evidence

## Data and definitions
- NBA play-by-play, 2014-15 to 2025-26 (12 seasons; 7.33M events). Regular season unless stated; playoffs used only for the playoff-minutes analysis.
- **Bench player:** not among the first five on the floor in that game (first lineup of the 1st quarter).
- **Segments:** consecutive play with the same 10 players and the same game state. Each has duration, points and possessions for both teams.
- **Possessions:** counted from possession-ending events (made field goals except and-ones, last made free throw of a trip excluding technical/flagrant/clear-path, defensive rebounds including team defensive rebounds, turnovers). 2025-26 uses its `team_possession` column.
- **Game states** (taken at the start of a stint): clutch = Q4/OT, last 5 minutes, within 5; close = within 5; competitive = 6–15 (under 16 after halftime); blowout = 20+, or 16+ after halftime.
- **Win probability** (used for the game-story chart only): per-season logistic regression on score margin and margin ÷ √(minutes left + 1); calibrated within 0.5–2.5 points in every band.

## Impact model
- Offense/defense regularized adjusted plus-minus: for every segment, two observations (each team on offense) with points per 100 possessions = season intercept + home edge + Σ offensive ratings of the 5 offensive players + Σ defensive ratings of the 5 defenders, weighted by possessions.
- Ridge penalty λ = 3000 (per possession), chosen by fitting on one half of a season and predicting the other half's lineup results (best among 1,000–50,000).
- **Recent level:** fit on the season plus the 5 prior seasons, each older season weighted 0.75× per year back. Standard errors from the ridge posterior (σ² (XᵀWX + λI)⁻¹), treating the weighted history as evidence.
- **Chance he helps** = Φ(net ÷ standard error).

## Evidence that shaped the dashboard
| Test | Result |
|---|---|
| History window: train on k prior seasons, predict next season's lineup results | vs. 1 season: +28–53% with 3, +40–65% with 5, +40–69% with 8; 0.75/yr decay slightly better than equal weights |
| Bench players (500+ min) called above/below average with 90% confidence, 2023-24 | one season 23 of 179 → with history 61 of 179 (similar every season) |
| Year-over-year repeat (1,053 player pairs, 500+ bench min both seasons) | crunch-time share 0.53; opposing starters faced 0.46; clutch share 0.44; one-season impact 0.27; defense 0.27; offense 0.16; off/def tilt 0.15; "comeback vs. lead protector" split 0.04; entry effect beyond lineup 0.05 |
| Team quality leak (corr. with team net rating) | raw bench on-court net 0.74; impact 0.41; within-team impact 0.01 (but reliability drops to 0.08) |
| Playoff minutes by coach-trust tier (915 bench players on playoff teams; traded players credited to the team they finished with) | dropped from rotation: low 55%, mid 38%, high 11%; rating carries into playoffs (slope 0.86, 90% CI 0.46–1.23) |
| Bench vs. starters (360 team-seasons) | pre-season bench rating adds to starters (R² 0.555 → 0.593); per point bench 0.86 vs. starters 0.97; bench strength repeats r = 0.55; 1 pt/game ≈ 2.4 wins |
| Portability | promoted to starter: rating holds (slope 0.87); changed teams: −0.77 per 100 vs. rating (90% CI −1.13 to −0.39) |
| Rejected (don't repeat, r ≤ 0.13) | fatigue within stint, bench trios, consistency, foul-trouble readiness, vs. starters, minutes elasticity, playoff riser, pair chemistry |

## Chart lab (38 ideas)
See `lab/ideas_index.json`: every idea has a label ("holds up" / "descriptive" / "don't use"), the evidence behind it, and caveats. Highlights: bench share of close late minutes fell from 43.8% to 36.8% (2014-15 → 2025-26); box-score style is stable (r 0.7–0.9) but barely related to impact (|r| ≤ 0.18).

## Data fixes
- 2016-17: 402 rows with an unquoted comma in `description` (repaired by `clean_csv.py`).
- 2019-20 to 2022-23: play-in games labeled "Regular Season" — filtered by `game_id` prefix.
- 2023-24: literal text "None" in coordinate columns → missing.
- Team-season tables were briefly double-counted (home/away halves) in six lab ideas; fixed and recomputed.
