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
