# Sub Advisor

A real-time substitution recommender for coaches. Pick your team, the opponent, the score and clock, and who is on the floor.
It answers: **who should come in, for whom, and how much does it help your win chance?** Reasons are one line each; the numbers are one click away.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```
Keep the folder structure exactly as shipped (`app.py`, `src/`, `data/` side by side). If you downloaded files one by one, use the zip instead.

## What you see
One page, no sidebar. Controls sit at the top: your team and the opponent, then one line each for your five and their five, then score, period, and clock. Nothing else shows until both lineups are filled in.
- **Recommendation (top):** SUB NOW / LEAN SUB / HOLD, who in for whom, win-chance upside, confidence, three plain-English reasons, next-best options.
- **Compare bench players (below it):** pick who is coming out and up to four candidates; side-by-side cards and a sentence on why #1 beats the rest (or "too close to call").
- **Show the numbers:** expanders under each section for scoring/defense impact, uncertainty, and chance the upgrade is real.
- **More options:** mark players unavailable, keep a player on the floor, or only consider resting certain players.
- **How this works:** a dropdown at the very bottom with the method and validation table.

## How the recommendation is made
1. Each player's **scoring and defense impact** (points per 100 possessions) comes from a ridge regression on ~57k stint observations, adjusted for teammates and opponents and shrunk toward average (`src/rapm.py`). Penalty chosen by game-grouped cross-validation.
2. In tight late games the ratings lean on a **leverage-weighted** fit (performance in high-pressure possessions).
3. A swap's value is `impact(in) - impact(out)`, with uncertainty from both players' posterior sds.
4. That gain is converted to **win-chance upside** over the next ~4 minutes using a win-probability model (margin and time left, out-of-fold log loss 0.478, well calibrated).
5. Verdict: SUB NOW needs at least +1.0% win chance and 80% certainty; LEAN SUB at least +0.5% and 70%; otherwise HOLD.

## What the opposing lineup does, and why it doesn't change the ranking
We tested whether lineup-specific matchups change who the best sub is, always out-of-sample (4-fold, grouped by game; baseline held-out error 3670.05, lower is better):

| Test (`src/validation/`) | Result |
|---|---|
| Style matchups, rim / mid / three attack vs. defenders (`test_style_matchups.py`) | 3669.8, no gain |
| Head-to-head player-pair history (`test_head_to_head.py`) | no detectable signal |
| Opponent-quality scaling (`test_opponent_quality.py`) | 3683.5, worse |
| Per-player sensitivity to opposing-unit strength, leak-free (`test_player_slopes.py`) | 3671.0, no gain |
| Fatigue, minutes since checking in (`test_fatigue.py`) | wrong sign: selection, not fatigue |

So the opposing lineup sets the expected edge and feeds the win-chance math, but the app does not claim player-vs-lineup effects the data cannot support. (An earlier version of the per-player test looked positive; it was leakage from using full-season ratings, and disappears when ratings are computed out-of-fold. The head-to-head test uses in-sample residuals, which biases slightly toward the null; any true spread is under ~2 pts/100.)

## Limits
- One season: individual ratings are noisy; every recommendation shows confidence. The tool picks the best of many swaps, so the top option's upside is a little optimistic.
- Fatigue, foul trouble and injuries are not modeled; use More options. Star players with modest one-season ratings can be recommended out; lock them with *Keep on the floor*.
- Win probability has no pre-game team-strength prior and a neutral-court assumption.
- Not exercised in a browser by the author; the engine and the app's logic were tested across 14 scenarios and all 30 teams.

## Rebuild the data (optional)
Place `2023-2024_combined_stats.csv` in `raw/`, then `pip install -r requirements-pipeline.txt` and `bash run_pipeline.sh` (~4 min on one CPU). `data/validation.json` holds the validation numbers recorded from `src/validation/` (those scripts need `work/` from the pipeline and `src/build.py`'s shot export).
