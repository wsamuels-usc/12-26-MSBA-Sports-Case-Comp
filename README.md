# Bench Explorer: Leverage-Weighted Bench Value (LBV)
**The Lou Will Believers**
Benjamin Cai, Will Samuels, Andy Chen, Alex Hsu, Eric Armstrong 
**USC MSBA Sports Analytics Case Competition, 2026.** Prompt: an interactive tool for coaches and GMs to judge the
true effectiveness, situational impact and strategic value of NBA bench players.

### ▶ Live dashboard: **https://yongguan0702.github.io/bench-explorer/** (public, no login)
### ▶ Streamlit app: **https://bench-explorer.streamlit.app/**

---

## The one sharp thing

**LBV = points a bench player added over a replacement-level player in a season**, counting each possession by how
much it could swing the game. A close possession late in the 4th quarter counts about 3.5×; garbage time counts
almost nothing (≈0.09×).

```
LBV = [ (offense rating − replacement) × leverage-weighted offensive possessions
      + (defense rating − replacement) × leverage-weighted defensive possessions ] / 100
```

- **Ratings** are lineup-adjusted plus-minus (ridge regression over 2.84M possessions). Each one is adjusted for the
  other nine players on the floor and pools three seasons of data, weighting the most recent most.
- **Replacement level** comes from the data: players outside their team's top 9 in minutes, set each season. A bench
  decision is about the alternative, which is the 10th man.
- **Leverage** is each possession's expected swing in win probability, from our own win-probability model (Brier 0.164
  on 2,654 held-out games, calibrated within 1 percentage point in every decile).
- Every value carries an **80% range**, so a coach can tell a real difference from noise.

Built only from the organizers' play-by-play: **12 seasons (2014-15 to 2025-26), 14,439 games, 1,483 bench-eligible
player-seasons.** No outside ratings, salaries or tracking data.

## What the dashboard does

| View | Question it answers | Who uses it |
|---|---|---|
| **Players** | Who adds the most value off the bench, and is the coach trusting the right players? LBV vs. crunch-time trust, with *Underused* and *Over-trusted* lists and a player profile (LBV range, career arc, role tags). | GM, coach |
| **Compare** | How do these players stack up side by side across seasons? Sortable table of every bench player: value, how he plays, role tags. | GM, analytics staff |
| **Coach** | It's the 4th quarter, down 4: should I sub, and who? Gives **SUB NOW / LEAN SUB / HOLD**, the swap, three plain reasons and the change in win chance. | Coach, in game |

Filters on every player view: season, team, bench definition, **situation** (home/away, back-to-back, trailing or
leading by 10+, clutch, high leverage) and **opponent defense** (top, middle or bottom 10).

## Key findings

1. **There is no "clutch bench specialist."** We tested every situation the prompt suggests (clutch, high leverage,
   home/away, back-to-backs, big leads and deficits, strong vs. weak defenses). A player's edge in one situation does not
   repeat between odd and even games (split-half r ≈ 0) or from season to season. The dashboard shows value *delivered*
   in a situation, not a fake "best in the clutch" ranking.
2. **Overall bench value is real and stable.** LBV per 100 repeats season to season at r = 0.88 for bench players.
3. **Coaches' trust predicts playoff roles.** 55% of low-trust bench players drop out of the playoff rotation, vs. 11% of
   high-trust ones. The Underused and Over-trusted lists show where trust and value disagree.
4. **Bench quality is worth as much per point as starter quality** (1 point per game ≈ 2.4 wins), yet coaches have
   cut the bench's share of close 4th-quarter minutes from 43.8% to 36.8% since 2014-15.
5. **Roles are stickier than results.** Style tags (rebounder, rim finisher, spot-up shooter) repeat next season 65–83%
   of the time, while one season of 3-point % is mostly noise for bench players.

## Repository guide

```
├── dashboard/        The deliverable: index.html + JSON data (open via the live link, or see "Run locally")
│   └── streamlit_app.py   Same dashboard served as a Streamlit app
├── docs/
│   ├── METHODS_LBV.md     Headline metric: definitions, validation, Q&A defenses, limits   ← start here
│   ├── METHODS.md         Supporting analysis: impact model, coach trust, playoffs, role tags, garbage time
│   └── REPRODUCE.md       Step-by-step rebuild from the raw play-by-play
├── pipeline/         All code that builds the data
│   ├── lbv/               LBV build: possessions → win prob & leverage → RAPM → situations → LBV
│   ├── lbvdash/           Writes the dashboard's JSON files
│   ├── core/              Cleaning, season pipeline, multi-season impact model, stability tests
│   ├── tags/              Role tags (Instant offense, 3-and-D, Rim protector…)
│   ├── gt/                Garbage-time-free ratings
│   ├── analyst/           Playoff, team-bench, portability and rejected-idea tests
│   ├── playoffs/          Playoff minutes for every player-season → dashboard/playoffs.json
│   └── lab/               Chart-lab idea builders
├── lab/              Chart lab: 38 explored ideas, each labeled "holds up" / "descriptive" / "don't use"
├── results/          Validation and result tables (results/lbv/ backs every number in METHODS_LBV.md)
└── requirements.txt
```

## Run locally

```bash
# Static dashboard (the pages load data with fetch, so serve the folder instead of opening the file)
cd dashboard && python -m http.server 8000        # open http://localhost:8000

# Or as a Streamlit app
pip install -r requirements.txt
cd dashboard && streamlit run streamlit_app.py
```

To rebuild every number from the raw play-by-play, see [`docs/REPRODUCE.md`](docs/REPRODUCE.md). The raw CSVs (~2.5 GB)
are not in the repo because they exceed GitHub's limits.

## Limitations

- Play-by-play only: no tracking, matchups (who guarded whom), positions, ages, contracts or injuries.
- Lineup-adjusted plus-minus is uncertain even with three seasons (typical bench player: ±1.75 per 100), so we show
  ranges instead of hiding the uncertainty.
- Ratings lag sudden breakouts because they lean on earlier seasons.
- Coach mode does not model fouls, fatigue or matchups.

## AI use disclosure

Built with substantial help from AI as an analysis and design assistant. It wrote and ran the data
pipeline, statistical tests and dashboard code under the team's direction and review. Analytical choices (what to
measure, what to drop, the dashboard's focus) were made by the team; every number comes from the scripts in this
repository.

Full list with the reasoning behind it: [`docs/METHODS_LBV.md` §5](docs/METHODS_LBV.md#5-questions-this-approach-cannot-answer).


