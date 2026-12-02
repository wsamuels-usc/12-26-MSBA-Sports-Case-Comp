# Methodology

How every number in the dashboard is built, and how we checked it. Built from the organizers' play-by-play files only.
Current build: one season (2023-24). Data notes: [`data_profile.md`](data_profile.md). Plan: [`../SPEC.md`](../SPEC.md).

## 1. Win-probability model (Phase 3)

Code: [`src/wp_model.py`](../src/wp_model.py). Fitted model and test results: `data/processed/wp_model.json`.

We built our own win-probability (WP) model. It is a logistic regression with one row per possession, seen from the
team with the ball. The target is whether that team won the game. With `m` = lead at the start of the possession,
`t` = minutes left in the game (in overtime, minutes left in that overtime), and `h` = +1 at home, −1 away:

| Feature | Formula | Why it's there |
|---|---|---|
| Margin | `m` | A bigger lead is safer. |
| Margin × time | `m / √(t + 0.25)` | A lead is worth more as time runs out. The score moves roughly like a random walk, so a lead's weight grows with 1/√(time left). The 0.25 minutes keeps `t = 0` finite. |
| Home × time | `h · √(t / 48)` | Home-court advantage only applies to the minutes still left to play. |
| Possession | `1 / √(t + 0.25)` | Having the ball is worth about a point, and that point matters more late. |
| Seconds remaining | `t / 48` | Lets the baseline shift over the game. |

**Training.** We trained on regular-season possessions. A separate rule applies only to the training set: the
2019-20 bubble restart (July 2020 on) and all of 2020-21 are left out, because home-court advantage nearly
disappeared in those games. The model is still applied to them (SPEC 6.6). The current build trains on 2023-24
(1,230 games, 242,759 possessions).

**Testing.** We held out 20% of games, chosen at random by game so no game is split between training and test,
and measured the model on them before refitting on every game.

| Held-out games (246) | Our model | Margin only | Coin flip |
|---|---|---|---|
| Brier score, all possessions (lower is better) | **0.160** | 0.164 | 0.250 |
| Brier score, last 5:00 of the 4th/OT | **0.059** | 0.079 | 0.250 |
| Largest gap between predicted and observed win rate, any WP bin | **1.8 points** | | |

![WP calibration](figures/wp_calibration.png)

*Left: predicted win probability against the actual win rate on held-out games (on the diagonal = well calibrated).
Right: the model's WP curves. A lead is worth more the less time is left, and the home team with the ball wins
54.7% of tied games at tip-off.*

**Sanity checks** (`src/validate.py`, Phase 3). WP rises with the lead at every time checked. A 3-point lead with
the ball is worth 96% with 0:30 left and 61% with 40:00 left.

## 2. Leverage

Leverage measures how much a possession can swing the game: the **expected absolute change in WP** over the
possession. For each possible result (0, 1, 2, 3 or 4 points, weighted by how often each happens league-wide), we
take the WP after the possession, with the other team in possession about 14.7 seconds later (the average
possession length), and subtract the WP now. When regulation or overtime runs out, the result is decided: a win,
a loss, or 0.5 for a tie. Leverage is scaled so the season's average possession = 1.

| 2023-24 | Mean leverage |
|---|---|
| All possessions | 1.00 |
| Clutch (last 5:00, margin ≤ 5) | 3.57 |
| Not clutch | 0.91 |
| Garbage time | 0.09 |

## 3. Game situations (SPEC 6.1)

Code: [`src/situations.py`](../src/situations.py). Every possession is tagged once from each team's point of view
(`possession_context.parquet`).

| Situation | Rule | Share of 2023-24 possessions |
|---|---|---|
| Garbage time | 4th quarter or OT with WP < 3% or > 97%. **Excluded from every option except "All, including garbage time."** | 11.4% |
| Clutch | Last 5:00 of the 4th or OT, margin ≤ 5. Split into leading or tied, and trailing. | 3.3% |
| High leverage | Top 20% of the season's possessions by leverage | 20.0% |
| Bench-unit stretch | First 6:00 of the 2nd and 4th quarters | 24.6% |
| Trailing / leading 10+ mid-game | Periods 2–3, behind / ahead by 10 or more | |
| After an opponent run | The next 3 possessions after the opponent's run first reaches 8 unanswered points (3.5 runs per game) | |
| Home / away; back-to-back | From the game's home team and the schedule. A back-to-back game is the second of two on consecutive days (13–17 per team). | |

How much garbage time is tagged depends on the 3%/97% threshold (`GARBAGE_WP` in `src/config.py`). At 3%/97%, a
game counts as garbage time from an 18-point lead with 12:00 left, 12 points with 6:00 left, 7 points with 2:00 left
and 5 points with 1:00 left. That covers 47% of 4th-quarter possessions, and 93% of games have some garbage time.
These rules are looser than common published ones, so they leave out more bench minutes.

## 4. Lineup-adjusted impact: RAPM (Phase 4)

Code: [`src/rapm.py`](../src/rapm.py). Output: `rapm.parquet` (estimates), `rapm_boot.parquet` (bootstrap draws),
`rapm_log.json` (every lambda tried and its cross-validated error).

Raw on/off reflects who a player shares the floor with and who he faces. A reserve who mostly plays against other
benches looks better than he is. RAPM separates each player's contribution with one regression over every
possession of the season:

- **One row per possession** (regular season, garbage time excluded). The target is 100 × points scored.
- **Columns:** +1 for each of the 5 offensive players (their offense coefficient), +1 for each of the 5 defenders
  (their defense coefficient), a home-court term and an intercept. Each coefficient is the change in points per 100
  possessions when that player replaces an average player, with the other nine held fixed.
- **Ridge penalty** λ pulls every player toward a prior so low-minute players don't get extreme values. The prior is
  league average (0) here, and the player's previous-season estimate once that season is processed (SPEC 6.6). The
  system is solved exactly: (X′WX + λP) b = X′W(y − X·prior). The intercept and home-court term are unpenalized.
- **λ chosen by 5-fold cross-validation over games:** λ = 3000. The full grid and errors are in `rapm_log.json`.
- **Offense RAPM** = his offense coefficient. **Defense RAPM** = minus his defense coefficient, so positive is good on
  both ends. **Net** = offense + defense.
- **Range:** the regression is refit on 100 resamples of games (bootstrap, same λ).

| Check (2023-24) | Result |
|---|---|
| Intercept / home court | 114.3 points per 100 / +1.2 per 100 for the home offense |
| Team sum of players' RAPM vs. team net rating | r = 0.99 (30 teams) |
| RAPM vs. raw on-court net, 3,000+ possessions | r = 0.79 (agrees in direction, differs where context matters) |
| Top 8 | Anunoby +5.3, Gilgeous-Alexander +4.9, George +4.9, White +4.8, Jokić +4.8, Hartenstein +4.6, Isaac +4.5, Caldwell-Pope +4.4 |

**Contexts (SPEC 6.3).** RAPM is also fit for three contexts: high-leverage possessions; vs. majority-starter
lineups (his offense on possessions where the defense had 3+ starters on, his defense where the offense did); and
vs. all-bench lineups. Each context fit uses his overall RAPM as its prior, with its own cross-validated λ.
**Finding:** in one season, cross-validation picks the largest λ tried (400,000) for every context except vs.-bench
defense. In other words, the data can't separate a player's impact in a context from his overall impact; context
numbers differ from overall by only 0.01-0.04 per 100 on average (at most 0.3). The dashboard shows them but says so. More seasons (Phase 4
time decay) are the fix.

**Season chaining (not active yet).** As SPEC asks, earlier seasons enter the fit down-weighted (0.5, 0.25), *and*
the previous season's estimate is the prior. Using both counts last season twice. The team should decide whether to
keep both when more seasons are loaded (`RAPM_DECAY` in `src/config.py`).

## 5. Replacement level and LBV (the headline metric)

Code: [`src/metrics.py`](../src/metrics.py). Output: `player_metrics.parquet`.

**Replacement level** [team decision, set in `src/config.py`]: the minutes-weighted average RAPM of players outside each
team's top 9 by minutes, the kind of player a team can find on short notice. 2023-24: offense −0.25,
defense −0.11, **net −0.36 per 100**.

**Leverage-Weighted Bench Value (LBV)**, in points over a replacement player for the season:

> LBV = [ (offense RAPM − replacement offense) × L_o + (defense RAPM − replacement defense) × L_d ] / 100

`L_o` and `L_d` are his offensive and defensive possessions **weighted by leverage** (average possession = 1,
garbage time ≈ 0, a tied last minute far above 1). They count only the games he is judged on: bench games for
bench-eligible players, all games for everyone else (so starters have a comparable baseline). The
**range** is the 10th–90th percentile of LBV across the 100 bootstrap fits (an 80% interval). Example: Naz Reid
+66 (range +5 to +118).

## 6. Situational splits and the verdict

On-court net rating per 100 possessions in each split: clutch vs. not; high vs. lower leverage; score state
(leading by 6+, within 5, trailing by 6+); opponent defense tier; opposing starters on the floor. Garbage time is
excluded from all of them. Small samples are **shrunk toward the player's overall on-court net**:

> shrunk = (n × split + k × overall) / (n + k)

`n` is the split's possessions. **k = 7,200 possessions**, estimated from the data by method of moments
(`estimate_prior_possessions`). The gap between a player's split and his overall number varies more than chance
by about 2.8 points per 100 (τ²≈ 8). Points per possession have variance 1.42, so k = 4·10⁴ × 1.42 / τ². The real
variation comes mostly from opponent defense tier (τ² ≈ 18); clutch and leverage splits show almost none (τ² ≈ 0 for
players with 1,000+ possessions). So the shrinkage is heavy by design: a bench player's 100 clutch possessions say
very little.

**Verdict** (one line per player): his net RAPM over replacement, plus the split whose shrunk value is furthest
above his overall number, if it is 1.5+ per 100 above (`VERDICT_MIN_GAP`) with 200+ possessions. Otherwise it says
"consistent across situations" (74 of 113 bench players in 2023-24).

## 7. Stability check

Code: [`src/stability.py`](../src/stability.py). Output: `stability.csv`.

SPEC asks for season-to-season correlations (2024-25 → 2025-26 and every consecutive pair). That code is in place
(`season_pairs`) and runs once two consecutive seasons are processed. Until then a **split-half** stand-in is used:
odd vs. even game numbers. Every metric is recomputed on each half, the halves are correlated across players (300+
minutes in each half), and the Spearman-Brown formula 2r/(1+r) converts that to full-season reliability.
Below 0.5 = **noisy**.

| Metric (2023-24, 258 player-teams) | Full-season reliability |
|---|---|
| 3PA rate, usage, assist rate, rebound rates, points/assists per 75 | 0.97–0.99 |
| Block rate, fouls, free-throw rate, charges | 0.89–0.94 |
| Turnover rate, steal rate | 0.81–0.82 |
| Team net / offense with him on | 0.78–0.79 |
| Scoring efficiency (TS%, eFG%) | 0.67 |
| **RAPM net** (offense 0.62, defense 0.50) | **0.65** |
| Offense on/off | 0.54 |
| **Net on/off** | **0.33, noisy** |
| **Defense on/off** | **0.19, noisy** |

Raw on/off, the usual "does the team win when he plays" number, is the least reliable measure we have. RAPM roughly
doubles its reliability, which is why the headline metric is built on RAPM.
