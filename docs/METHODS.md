# Supporting analysis: methods and evidence

This file covers the analysis built before and alongside the headline LBV metric (see [`METHODS_LBV.md`](METHODS_LBV.md)):
the multi-season impact model, coach trust, playoff rotations, role tags, garbage time and the chart lab. These feed the
dashboard's player profiles, role tags and Compare view.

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
See [`lab/ideas_index.json`](../lab/ideas_index.json): every idea has a label ("holds up" / "descriptive" / "don't use"), the evidence behind it, and caveats. Highlights: bench share of close late minutes fell from 43.8% to 36.8% (2014-15 → 2025-26); box-score style is stable (r 0.7–0.9) but barely related to impact (|r| ≤ 0.18).

## Data fixes
- 2016-17: 402 rows with an unquoted comma in `description` (repaired by `clean_csv.py`).
- 2019-20 to 2022-23: play-in games labeled "Regular Season" — filtered by `game_id` prefix.
- 2023-24: literal text "None" in coordinate columns → missing.
- Team-season tables were briefly double-counted (home/away halves) in six lab ideas; fixed and recomputed.

## What the supporting measures mean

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

## Supporting findings

1. **More seasons matter.** Using 5 prior seasons predicts next-season lineup results 40–65% better than one season; gains level off after ~5.
2. **Coach trust is stable; one season of results is noisy.** Crunch-time share repeats year to year at r = 0.53 vs. 0.27 for one-season impact. With history, the bench players we can call above/below average with 90% confidence go from 23 to 61 of 179 (2023-24).
3. **Trust predicts playoff roles.** 55% of low-trust bench players drop out of the playoff rotation vs. 11% of high-trust ones (players traded mid-season are credited to the team they finished with; `pipeline/playoffs/build_playoffs_all.py`).
4. **Bench quality is worth as much per point as starter quality**, and better benches win more than their starters alone predict.
5. **Not real skills (tested, don't repeat):** "comeback specialist", foul-trouble readiness, holding up vs. starters or with more minutes, playoff risers, bench–starter chemistry, game-to-game consistency.
6. **Roles are stickier than results.** Style tags repeat next season far above chance (Rebounder 82%, Rim finisher 83%, Doesn't space the floor 83%, Spot-up shooter 67%, Instant offense 65%), while combination and accuracy tags vary more (3-and-D 20%, Glue guy 35%).
7. **Garbage time is a bench problem, but it doesn't drive our ratings.** Bench players play 91% of garbage-time minutes (7.4% of all bench minutes vs. 0.4% for starters), yet removing it leaves impact almost unchanged (r = 0.98; 2% of bench players move more than 1 point per 100; no one flips between likely helps and likely hurts), because the model already adjusts for the opposing (also bench-heavy) lineups.
8. **Three-point % is mostly noise for bench players.** Next-season correlation is about 0.2; our data puts the point where 3P% is half skill at about 790 attempts, in line with published research. Shrinking toward average before tagging cuts next-season prediction error by ~20%.
9. **League trend:** coaches have pulled benches out of close 4th quarters (bench share 43.8% → 36.8%, 2014-15 → 2025-26) while the bench's share of all minutes stayed ~38%.

## Limitations of the supporting analysis

- Impact uses all minutes (starts included) to separate players from teammates; bench context comes from bench-only usage stats.
- Some team quality still leaks into impact (r ≈ 0.4 with team net rating); a fully within-team version removes it but is much noisier.
- "Recent level" assumes skill carries over between seasons; it lags real breakouts (e.g., Naz Reid 2023-24).
- Only the competition's play-by-play data is used — no ages, contracts or injuries.
