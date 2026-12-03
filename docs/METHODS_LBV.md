# LBV methodology (multi-season build, 2014-15 to 2025-26)

Scope: regular season only (game_id prefix `002`, which includes NBA Cup group and knockout games), 12 seasons,
14,439 games, 2.84 million possessions. Every league-relative quantity (leverage scale, high-leverage cutoff, defense
tiers, replacement level) is computed within its own season. Code: [`pipeline/lbv/`](../pipeline/lbv/) (run order in its README). All numbers
below come from [`results/lbv/validation.json`](../results/lbv/validation.json) and the CSVs next to it.

Sign convention everywhere: **positive is good on both ends** (`d` > 0 = good defense). All ratings are points per 100
possessions.

## 1. Definitions

**Possession** (Will's rules, ported from `src/possessions.py`). A possession ends on a made field goal (unless an
and-1 free throw follows, then the free throw ends it), a turnover, the made last free throw of a regular trip
(technical, flagrant and clear-path free throws never end one), a real defensive rebound (rebounds after a missed
non-final free throw are dead-ball and ignored), or the end of a period. Every event row belongs to exactly one
possession. The ten players of a possession are the lineup on its last row; free-throw rows keep their own lineup, so
free-throw points go to the lineup recorded on those rows. Margin and time left are taken at the start of the
possession.

**Starter / bench.** Starter in a game = in the first lineup of period 1. Per player-team-season: GP (games with
minutes > 0), GS, bench % = share of games not started, MPG. **Bench-eligible** = bench % >= 50%, GP >= 40, MPG >= 15
(parameters in `common.py`). Bench-eligible players are judged on the games they came off the bench; everyone else on
all games, so starters have a comparable baseline. Traded players get one row per team.

**Win probability (WP).** One logistic regression pooled over all seasons, one row per possession from the offense's
point of view, target = offense wins the game. With m = margin (offense minus defense), t = minutes left (in overtime:
left in that overtime), h = +1 home / -1 away:

| Feature | Formula | Coefficient |
|---|---|---|
| margin | m | -0.0206 |
| margin x time | m / sqrt(t + 0.25) | 0.7365 |
| home | h * sqrt(t / 48) | 0.2880 |
| possession | 1 / sqrt(t + 0.25) | 0.4217 |
| seconds remaining | t / 48 | 0.0004 |
| intercept | | -0.0139 |

Training set: 13,271 games (2.61 million possessions). Left out of training only: 2019-20 games from July 2020 on and
all of 2020-21 (1,168 games). The model is still applied to those games.

**Leverage.** For each possession, the expected absolute change in WP: sum over k = 0..4 points of P(k) x
|WP after k points - WP before|, with P(k) the league frequencies (0: 49.5%, 1: 3.3%, 2: 33.5%, 3: 13.4%, 4: 0.2%) and
"after" = the other team has the ball one average possession (14.75 s) later. If the clock runs out, the result is
decided (win 1, loss 0, tie 0.5). Scaled so each season's average regular-season possession = 1. One value per
possession, the same for both teams.

**Flags.** Garbage time = 4th quarter or overtime with WP < 3% or > 97%. Clutch = last 5:00 of the 4th or overtime with
the margin within 5. High leverage = top 20% of the season's possessions by leverage.

**RAPM** (Will's spec). For each season s, a ridge regression on the non-garbage possessions of seasons s, s-1 and s-2:

    100 x points = intercept[season] + home x (+1 offense at home / -1 away)
                   + offensive coefficients of the 5 on offense + defensive coefficients of the 5 defenders

- Row weights 1.0 / 0.5 / 0.25 for the current season, one back, two back.
- The penalty pulls each player toward his estimate from the fit for season s-1 (the chain), or toward 0 if he has none.
  Home term and season intercepts are not penalized.
- `o` = offensive coefficient, `d` = minus the defensive coefficient, `net` = o + d.
- Lambda by cross-validation: for each lambda on the grid the whole chain is run, and in every season 5 folds of games
  are held out; error is measured on held-out current-season possessions. One lambda for all seasons (lowest pooled
  error) so ratings are on one scale: **lambda = 6,000**. Per-season optima ranged from 2,000 to 12,000; the curve is
  flat near the minimum (`lambda_cv.csv`).
- Uncertainty: posterior covariance sigma^2 (X'WX + lambda P)^-1, sigma = residual sd (about 118 points per 100).

**Replacement level.** Per season, the possession-weighted average RAPM (offense and defense separately) of players
outside their team's top 9 by minutes (`replacement.csv`). It sits 0.5 to 1.4 points per 100 below the league's
possession-weighted average player (1.4 in 2023-24, 1.2 in 2025-26).

**LBV** (season total, points over a replacement player):

    LBV = [ (o - repl_o) x L_o + (d - repl_d) x L_d ] / 100

L_o, L_d = his leverage-weighted offensive and defensive possessions in the games he is judged on (garbage time is
included but carries leverage of about 0.09). **LBV per 100** = net - (repl_o + repl_d).

**LBV range.** `lbv_lo` / `lbv_hi` are an **80% interval** (10th to 90th percentile) from the posterior covariance; LBV
is a linear function of the coefficients, so the replacement level's own uncertainty and the offense-defense
covariance are included exactly. `lbv_lo_boot` / `lbv_hi_boot` are Will's method (100 game-bootstrap refits per season,
replacement recomputed in each draw, re-centered on the point estimate), also 80%.

**Situational score** (SITUATIONAL_LBV sections 2 to 4). For every possession and each player on the floor, the
residual is what happened minus what the other nine players' previous-season RAPM (same-season for players with no
previous estimate, and for all of 2014-15) plus home court predict. For a player-team-season and a slice, each side
separately:

    raw   = 100 x mean residual in the slice          (his own level there, other nine removed)
    All:    score = RAPM + w x (raw_All - RAPM)
    other:  score = parent score + w x [ (raw - raw_All + score_All) - parent score ]
    w = n / (n + k),   SE = 100 x sigma / sqrt(n + k)

Parents: Home, Away, Back-to-back, Trailing 10+, Leading 10+, High leverage -> All -> overall RAPM; Clutch (any) ->
High leverage; Clutch trailing and Clutch leading/tied -> Clutch (any); any situation x defense tier -> the same
situation over all defenses; coach cell (time x score) -> same score bucket over all times -> All. Garbage time is
excluded from every slice. Slices use the player's judged games.

**k per situation** (split-half). Among bench-eligible player-seasons with at least 100 possessions in the slice (per
side), the slice's deviation from its parent is computed separately on odd and even team games; r_half is the
correlation across players, r = 2 r_half / (1 + r_half), k = n_bar (1 - r) / r. If r <= 0.05 the situation is flagged
"no consistent difference" and k is set at r = 0.05, so the score is almost entirely the parent.

**Ladder.** (1) single season if w >= 0.5; (2) otherwise pool the slice's deviations over this season and the player's
two previous seasons with weights 1 / 0.5 / 0.25 (`ladder = pooled3`); (3) the parent chain above is always the prior;
(4, 5) flags for display: `ok` (w >= 0.5), `limited` (0.25 to 0.5), `thin` (w < 0.25 or fewer than 50 possessions per
side).

**Situational LBV per 100** = net score - replacement. **Situational LBV total** = [(score_off - repl_o) x leverage on
offense in the slice + (score_def - repl_d) x leverage on defense in the slice] / 100: value delivered there, never a
"who handles it best" ranking.

**Opponent defense tier.** Teams ranked within the season by points allowed per 100 possessions (our possession
counts): top 10, middle 10, bottom 10.

**Coach-tab buckets.** Time: Q1-Q3, Q4 before the last 6:00, Q4 last 6:00 plus overtime. Score from the player's team's
view at the start of the possession: down 11+, down 6-10, down 1-5, tied, up 1-5, up 6-10, up 11+.

## 2. Choices and approximations (where this differs from the letter of the two spec files)

1. **Player identity is the name string.** No ID system was built; names are consistent in the combined database. Two
   different players with an identical name would be merged, and a mid-career name change would split a player and
   break his prior chain. Not audited.
2. **Garbage time is left out of the RAPM fit** (as in Will's 2023-24 code) and of all situational slices. It stays in
   LBV's possession totals with its near-zero leverage.
3. **One lambda for all seasons** instead of one per season, chosen on pooled CV error.
4. **LBV range is posterior-based**, not bootstrap. The bootstrap range is also delivered. The bootstrap only measures
   sampling noise around a fixed prior and is about half as wide (median sd ratio 0.46 for bench-eligible players);
   the posterior range is the more conservative of the two. Neither includes the uncertainty of the previous-season
   prior itself.
5. **Residual centering.** The spec subtracts league points per possession. Because the possession-weighted average
   RAPM is not zero (see item 9), that leaves a league-wide bias (2023-24: -2.4 on offense, +4.0 on defense per 100).
   The expectation's intercept is therefore set per season and side so the league's mean residual equals the league's
   mean RAPM.
6. **Deviation from own level.** A slice moves the score only through its difference from the player's own
   all-situations level (the re-basing term above), and k is estimated from the deviation from the parent slice in the
   same half-sample, with n_bar adjusted for the overlap between slice and parent. The spec's literal version
   (deviation from overall RAPM) is logged as `r_vs_overall_rapm` in `situ_k.csv`; it lets a player's general gap
   between raw results and RAPM pass as a situational skill.
7. **Top-level situations shrink toward the All score**, which itself shrinks toward overall RAPM.
8. **k thresholds.** Clutch slices rarely reach 100 possessions for a bench player (median 40 per side), so the
   threshold drops to 50 (clutch) or 30 (clutch sub-slices, clutch x tier) when fewer than 1,000 observations qualify;
   `min_poss` in `situ_k.csv` records it. Defense tiers share one k per situation (three tiers pooled); the seven score
   buckets share one k; the 21 coach cells share one k.
9. **RAPM's zero is not the league average.** Along the chain the possession-weighted mean rating drifts up (net +0.25
   in 2014-15 to about +1.6 by 2023-24) because returning players carry priors and new players start at 0; the season
   intercepts absorb it. Only differences matter, and LBV always subtracts the same-season replacement level.
   `replacement.csv` lists `lg_mean_o` / `lg_mean_d` for a "vs. league average" display.
10. **Chain warm-up.** 2014-15 has no prior and one season of data; 2015-16 has two. Ratings are visibly compressed in
    the first seasons (sd of `o` 0.83 in 2014-15, 1.25 in 2015-16, about 1.5 to 1.8 from 2016-17).
11. **Back-to-back** is computed from regular-season games only.
12. **22 possessions dropped**: one double-overtime period (game 0021901281, 2019-20) has no lineups in the source.
13. **Defense tiers use same-season, full-season ratings**, so early-season games are tiered with information from
    later games.
14. **Bench thresholds are fixed at the defaults** in the delivered tables. `lbv/tmp/slices_<season>.pkl` keeps sums by
    game role (started / bench), so other thresholds only need step 5 rerun.
15. **Pooling across seasons** uses the same player's rows on any team in the two previous seasons. Coach cells and
    tier slices are pooled the same way.
16. **The SE column is the spec's formula.** It is the uncertainty of the slice relative to its prior and does not
    include the uncertainty of the overall rating (`sd_net` in `lbv_players.csv`).

## 3. Validation results

**Data checks, all 12 seasons**

| Check | Result |
|---|---|
| Regular-season games | 1,230 per season; 1,059 in 2019-20 and 1,080 in 2020-21 (shortened seasons) |
| Points from events = final score | every game in every season |
| Team minutes = 240 (+25 per OT) | every team-game except 4 (2 in 2015-16; 2 in 2019-20, the game with missing lineups) |
| Five starters per team-game | 100% |
| Possessions per team-game | season means 94.5 (2014-15) to 100.6 (2019-20); 1st to 99th percentile 84 to 117 |
| Event count vs FGA + 0.44 FTA - OREB + TOV | r = 0.93 to 0.95; formula 2.3 to 2.6 higher per team-game |
| Same, also subtracting live team offensive rebounds | r = 0.96 to 0.98; within about 1.5 possessions |
| 2023-24 possession count | 242,759, identical to Will's table |
| 2025-26 defense ranking | OKC, DET, SAS, BOS at the top; WAS, UTA, SAC at the bottom, as in Will's check. Our ratings are about 2.6 higher (OKC 107.4) because event-counted possessions are lower than the formula's |

**WP model** (2,654 held-out games, 520,779 possessions)

| Measure | Value |
|---|---|
| Brier score | 0.1644 (margin-only model 0.1711, coin flip 0.25) |
| Brier, last 5:00 of 4th/OT | 0.0647 (margin-only 0.0884) |
| Largest calibration gap | 0.009 |
| Brier on the excluded bubble and 2020-21 games | 0.1670 |

| Predicted WP bin | Possessions | Mean predicted | Observed win rate |
|---|---|---|---|
| 0-10% | 59,999 | 0.033 | 0.025 |
| 10-20% | 35,978 | 0.150 | 0.149 |
| 20-30% | 41,926 | 0.252 | 0.247 |
| 30-40% | 52,033 | 0.350 | 0.347 |
| 40-50% | 70,974 | 0.448 | 0.447 |
| 50-60% | 70,543 | 0.553 | 0.552 |
| 60-70% | 51,852 | 0.650 | 0.653 |
| 70-80% | 42,190 | 0.748 | 0.753 |
| 80-90% | 35,986 | 0.850 | 0.854 |
| 90-100% | 59,298 | 0.967 | 0.976 |

**Leverage**: season mean exactly 1; garbage time averages 0.08 to 0.10 (9.5% to 11.3% of possessions); clutch
possessions average 3.28 to 3.60 (2023-24: 3.52, Will's figure 3.57); maximum about 18 to 19.

**RAPM**: pooled CV error 13,750.2 at lambda 6,000 (13,760.3 at 500; 13,756.1 at 25,000). On identical 2023-24 folds
the chain beats a single-season fit with prior 0 at every lambda (best 14,129.5 vs 14,133.6;
`rapm_chain_vs_single_2023_24.json`). Home court 0.80 to 1.56 points per 100 by season (lowest in 2020-21 and 2021-22).
Median posterior sd of LBV per 100 for bench-eligible players: 1.75.

**Situational scores**

- Residuals for "All": possession-weighted league mean of raw minus RAPM is +0.01 (offense) and +0.09 (defense) per 100
  after centering.
- "All" raw vs overall RAPM net: r = 0.49 (all players), 0.58 (bench-eligible). "All" shrunk score vs RAPM net:
  r = 0.95, mean absolute difference 0.73 per 100.
- r and k per situation: table below (`situ_k.csv` has offense and defense separately and the spec-literal r).
- Median possessions per side for a bench-eligible player-season: All 1,726; Home 862; Away 851; High leverage 376;
  Back-to-back 299; Leading 10+ 213; Trailing 10+ 211; Clutch 40; Clutch leading/tied 22; Clutch trailing 18; any
  situation x one defense tier is about a third of that (Clutch x tier: 13 to 14). Full table:
  `situ_sample_sizes.csv`.

| Situation | Parent | r_half | r | Median n | k | Verdict |
|---|---|---|---|---|---|---|
| All | overall RAPM | 0.122 | 0.217 | 1,724 | 6,213 | signal |
| Home | All | 0.024 | 0.046 | 861 | 33,733 | no consistent difference |
| Away | All | 0.018 | 0.035 | 851 | 32,674 | no consistent difference |
| Back-to-back | All | -0.033 | -0.068 | 309 | 7,251 | no consistent difference |
| Trailing 10+ (Q1-Q3) | All | 0.011 | 0.022 | 224 | 4,918 | no consistent difference |
| Leading 10+ (Q1-Q3) | All | -0.018 | -0.037 | 245 | 5,426 | no consistent difference |
| High leverage | All | 0.011 | 0.021 | 379 | 9,299 | no consistent difference |
| Clutch (any) | High leverage | 0.011 | 0.021 | 81 | 1,824 | no consistent difference |
| Clutch trailing | Clutch | -0.032 | -0.066 | 44 | 1,784 | no consistent difference |
| Clutch leading/tied | Clutch | -0.020 | -0.040 | 49 | 2,437 | no consistent difference |
| All x defense tier | All | 0.013 | 0.025 | 571 | 16,459 | no consistent difference |
| Home x tier | Home | -0.011 | -0.022 | 298 | 8,773 | no consistent difference |
| Away x tier | Away | -0.020 | -0.041 | 292 | 8,592 | no consistent difference |
| Back-to-back x tier | Back-to-back | -0.007 | -0.014 | 158 | 5,400 | no consistent difference |
| Trailing 10+ x tier | Trailing 10+ | 0.013 | 0.025 | 136 | 4,830 | no consistent difference |
| Leading 10+ x tier | Leading 10+ | -0.005 | -0.010 | 143 | 4,945 | no consistent difference |
| Clutch x tier | Clutch | 0.033 | 0.064 | 44 | 1,201 | marginal (r_half is 1.3 standard errors from 0) |
| Clutch trailing x tier | Clutch trailing | 0.005 | 0.009 | 36 | 1,431 | no consistent difference |
| Clutch leading/tied x tier | Clutch leading/tied | -0.024 | -0.048 | 38 | 1,489 | no consistent difference |
| High leverage x tier | High leverage | 0.032 | 0.061 | 159 | 3,906 | marginal (2.5 standard errors) |
| Coach: score bucket | All | 0.039 | 0.076 | 269 | 3,941 | weak signal |
| Coach: time x score cell | score bucket | 0.016 | 0.032 | 220 | 22,906 | no consistent difference |

Median n in the table is among the player-seasons that entered the estimate; k uses the overlap-adjusted n.

**What this means.** Beyond a player's overall level, the play-by-play shows no repeatable player-specific difference
in any of the ten situations. Every situational slice ends up `thin` (median w 0.02 to 0.06; "All" has median w 0.30),
so situational scores are the player's overall value with a small adjustment. By the spec's own rule these situations
should not be offered as "who handles it best" rankings; the supportable views are the overall LBV per 100 with the
evidence line, and situational LBV total (how much value he delivered in those possessions).

**Season-to-season stability** (same player, consecutive seasons)

| Quantity | r | Pairs |
|---|---|---|
| LBV per 100, all players with 100+ minutes | 0.92 | 4,090 |
| LBV per 100, bench-eligible in both seasons | 0.88 | 564 |
| LBV total, bench-eligible in both seasons | 0.83 | 564 |
| "All" situational score, single season | 0.69 | 564 |
| Home / Away / Back-to-back / High leverage score, single season | 0.68 | 546 to 564 |
| Trailing 10+ / Leading 10+ score, single season | 0.67 / 0.64 | 454 / 429 |
| Clutch score, single season (50+ possessions per side) | 0.61 | 150 |
| Any situation's score minus overall RAPM | -0.08 to +0.03 | same |

The high stability of LBV per 100 is partly built in: each season's RAPM reuses the two previous seasons' possessions
and starts from the previous estimate. The situational scores' stability comes entirely from the overall rating; the
situation-specific part does not repeat (`situ_stability.csv`).

**2023-24 vs Will's published tables** (`compare_will_2023_24.json`; his RAPM is single-season with prior 0 and
lambda 3,000)

| Quantity | Result |
|---|---|
| Possessions | 242,759 in both |
| GP, MPG, bench %, judged possessions, leverage-weighted possessions | r = 1.00; 113 bench-eligible players in both |
| Clutch mean leverage / garbage share | 3.52 / 11.1% here; 3.57 / 11.5% his |
| RAPM net | r = 0.67; sd 2.56 here vs 1.81 his |
| LBV, all matched players | r = 0.77 |
| LBV, bench-eligible | r = 0.57 (Spearman 0.61); 6 of the top 10 in common |
| Median 80% range width, bench-eligible | 84 points here (posterior), 40 (our bootstrap), 64 (his bootstrap) |

The gap in ratings is the model, not the data: three seasons with decay and a previous-season prior against one season
shrunk to zero. Players with a long record that disagrees with their 2023-24 season move the most (Norman Powell: -3.8
per 100 over replacement here, +1.8 in his table).

## 4. Q&A defenses

- **Why three seasons and a prior?** One season of plus-minus is too noisy for a bench player. On the same held-out
  2023-24 games the chain predicts better than a single-season fit at every lambda, and the spec's decay keeps the
  current season dominant.
- **How was lambda picked?** Cross-validation on held-out current-season games across all 12 seasons; 6,000 minimized
  the pooled error and the curve is flat from 3,000 to 8,000.
- **Why is the range so wide?** Adjusted plus-minus is uncertain even with three seasons: a typical bench player's
  rating has a posterior sd of about 1.75 per 100. We show the 80% interval instead of hiding it. The narrower
  bootstrap range answers a smaller question (how much would the estimate move with a different sample of games).
- **Why replacement and not average?** A bench decision is about the alternative, which is the 10th man or a call-up.
  Replacement is defined from the data: players outside each team's top 9 by minutes.
- **Why weight by leverage?** Possessions that cannot change the result should not earn value. Garbage time carries
  about 0.09 of an average possession; a clutch possession about 3.5.
- **Is the WP model any good?** Brier 0.164 on 2,654 held-out games against 0.171 for margin alone, and within one
  point of perfect calibration in every decile.
- **Why not filter and show raw on/off in the clutch?** Bench players mostly face benches, and small slices swing
  wildly. The situational score adjusts for the other nine and moves away from the overall level only as far as the
  evidence allows.
- **So your clutch ranking is mostly the overall ranking?** Yes, and the dashboard says so. We measured how much
  clutch performance repeats between odd and even games (r = 0.02) and between seasons (about 0 once the overall
  level is removed). Presenting it as a skill would be presenting noise.
- **Is the situational score a second metric?** No. It is LBV's own impact term measured inside a situation.
- **Why does Norman Powell rate poorly in 2023-24?** The rating is three seasons of lineup-adjusted results with a
  prior from earlier seasons, not his 2023-24 scoring. His two previous seasons were strongly negative on defense; the
  estimate moves toward his current form by 2024-25 and 2025-26.
- **Bubble and empty-arena seasons?** Included everywhere except WP training; flagged in `replacement.csv`. The home
  term shows the effect: 0.88 points per 100 in the 2020-21 fit and 0.80 in 2021-22 (whose window still includes
  2020-21), against 1.2 to 1.6 before.

## 5. Questions this approach cannot answer

- Matchups against a specific player (who guarded whom): needs tracking data.
- Positional fit, or "do we need a big or a guard": no position data allowed.
- Play types (after timeouts, pick-and-roll, isolation): not in the play-by-play.
- Two-player chemistry: not built.
- Fatigue within a game: not built.
- Who is a clutch, home, back-to-back, comeback or front-running specialist: measured, and the data show no
  consistent difference between players beyond their overall value.

## 6. Output files

Written to `$BENCH_WORK/lbv/out/`. The smaller tables are committed in [`results/lbv/`](../results/lbv/); `situ.csv` and
`coach_cells.csv` are too large and are rebuilt by the pipeline (their dashboard-ready form is in `dashboard/situ.json`
and `dashboard/coach_lbv.json`).

| File | Rows | Content |
|---|---|---|
| `lbv_players.csv` | 6,139 | One row per player-team-season with 100+ minutes (1,483 bench-eligible) |
| `situ.csv` | 223,009 | Player-team-season x situation x tier (`all`, `top`, `mid`, `bottom`) |
| `coach_cells.csv` | 160,681 | Player-team-season x time bucket x score bucket; `time_bucket = All times` rows are the parent level |
| `situ_k.csv` | 22 | r and k per situation |
| `wp_model.json`, `lambda_cv.csv`, `replacement.csv` | | Model coefficients, Brier and calibration; CV curves; replacement level per season |
| `situ_stability.csv`, `situ_sample_sizes.csv`, `team_def_tiers.csv`, `validation.json`, `compare_will_2023_24.json`, `rapm_chain_vs_single_2023_24.json` | | Supporting validation tables |
