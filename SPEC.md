# SPEC.md — What to build

Rules and data facts are in `CLAUDE.md`. This file covers **what** to build and **in what order**.
Sections marked **[WILL]** / **[TEAM]** are still open. When the plan changes, update this file, not just the chat.

---

## 1. The decision this tool supports
Who the tool is for: an NBA GM weighing the productivity and impact of bench players across different situations, against different types of lineups, and in totality. This analysis can be used to weigh his team's own bench players against starters, bench players against each other, or bench players from other teams against his own players to determine where "diamonds in the rough" can be found. There is no access to salary data across any of our datasets, but this type of information can help a GM decide which free agents/players are undervalued that he can sign or trade for, which players are overrated, and will be beneficial in optimizing the team while dealing with the pressure of having to allocate a certain amount of salary. Basically everything about this dashboard will be applicable to coaches and analytics executives as well.

The dashboard covers all 30 NBA teams and every player. Bench players are the focus; starters stay in as the comparison baseline.

## 2. The "one sharp thing"
**[TEAM — confirm]** Draft headline metric, working name **Leverage-Weighted Bench Value (LBV)**:
- Impact = multi-season RAPM (offense + defense), per 100 possessions, opponent-adjusted by design.
- Value = (impact − replacement level) × possessions played off the bench, **weighted by leverage**
  (clutch/close minutes count more, garbage time counts ~0).
- One-line verdict per player, e.g. "+3.1 per 100 over replacement; strongest in close 4th quarters."

## 3. Build phases (each has a "done when")
**Build and validate every phase on 2023-24 first. Run the full set of seasons only after Phase 4 passes on one season** (see section 6.6).

### Phase 1 — Clean (Must)
- Load each season from `data/raw/*.csv.gz` (read compressed, never unzipped to disk), apply every fix in CLAUDE.md
  "Known quirks," and write `events_clean.parquet`.
- **Raw formats differ by season** (columns, player IDs, how substitution rows show lineups, rebound labels). The clean step
  maps every season into **one common schema** so later phases never branch on season. Each season's differences
  are recorded in `docs/data_profile.md`.
- Assign `player_id` using section 6.7 (real IDs where the file has them, name-based IDs with safeguards where it doesn't).
- Build `player_games` with player_id, team, season, phase, started, minutes, and bench flag.
- Build `player_roles` (per player-team-season) with GP, GS, bench %, MPG, and bench-eligible flag.
- **Done when:** team minutes = 240/game (+OT), game counts = 1,230 RS per season, final scores match, and the
  player-identity report (section 6.7) is written.

### Phase 2 — Possessions & stints (Must)
- Possession table: offense team, defense team, 10 players on court, points, start/end time,
  game state at the start (margin, seconds left, period), and the FT-at-time-of-foul rule.
  (In 2023-24 the source already gives free-throw rows the lineup from the time of the foul, even after a substitution
  on the same whistle. Use each row's own lineup, don't forward-fill across it, and re-check this for every season.)
- Stint table: continuous stretches with the same 10 players (duration, possessions, points for/against).
- Team ratings per season (ORtg, DRtg, Net, Pace), computed leaving out each team's own games for opponent tiers.
- Lineup composition on every possession (see section 6.2): number of that game's starters on the floor
  for both the player's own five and the opposing five.
- **Done when:** possessions ≈ 95–110 per team-game, formula vs. event counts agree, and the DRtg ranking passes the sanity check.

### Phase 3 — Context model (Must)
- Win-probability model: logistic regression on score margin, seconds remaining, possession, home,
  and margin × time interaction. Train on regular-season games from the working seasons. Report a calibration
  plot and Brier score in `docs/methodology.md`.
- Tag each possession with WP, **leverage** (expected |ΔWP| of the possession, scaled so the average = 1),
  clutch flag, garbage-time flag (WP <3% or >97% in the 4th/OT), opponent defense tier
  (elite / good / average / poor), and opposing starters on the floor (0–2 / 3 / 4–5).
- Also tag every possession with each **game situation in section 6.1** and each **opponent/lineup filter in section 6.2**.

### Phase 4 — Impact metrics (Must)
- RAPM: ridge regression on possessions, separate offense and defense.
  - Time decay: weight current season 1.0, previous 0.5, two back 0.25.
  - Prior: shrink each player toward his previous-season estimate, not toward 0.
  - Choose lambda by cross-validation and log it.
- Replacement level: **[TEAM decide]**, e.g. average RAPM of players outside each team's top-9 by minutes.
- LBV (section 2).
- Situational splits (on-court net rating per 100, shrunk toward the player's overall number): clutch vs. non-clutch,
  by opponent defense tier, by opposing starters on the floor, by score state (leading / close / trailing).
- Production profile from play-by-play only: shots per 100, relative TS%, 3PA rate, FT rate, AST & rim-AST per 100,
  TOV%, OREB (own miss vs. teammate's miss), DREB%, STL/BLK per 100, foul rate, charges drawn.
- Also build the **on/off metrics in section 6.3** and the **efficiency metrics in section 6.4**.
- Build the **filter table in section 6.0** last, after RAPM exists (one opponent filter depends on it).
- Stability check: correlate each metric 2024-25 → 2025-26. Report it; drop or flag noisy metrics.
- **Done when:** the metrics table is written, the stability check is reported, and the top/bottom names pass a smell test.

### Phase 5 — Dashboard (Must)
See section 4.

### Phase 6 — Repo & deploy (Must)
- README: setup, how to rebuild from raw data, methodology summary, data limitations.
- `docs/methodology.md`: definitions, WP model, RAPM, leverage, validation results.
- Deploy to Streamlit Community Cloud. Check that the public link works **before Thursday 12:00 noon PT**.

## 4. Dashboard spec
Reference: `docs/reference/databallr_reference.png`. **Keep** the side-by-side player comparison and percentile bars.
**Change:** far fewer metrics, plain-English labels, sections organized around questions, and game context front and center.

### Navigation and layout (Must)
The dashboard must be **easy to navigate and never overwhelming**. A GM should understand each screen in a few seconds.
- **Use tabs, not one long page.** Each tab answers one question and has **one main chart or table**.
  1. **Bench Rankings:** the LBV leaderboard (the one sharp thing). The default landing tab.
  2. **Player Profile:** one player's card, with a **season dropdown** and a season-by-season trend of his headline numbers.
     The card's sections (impact, pressure moments, opponents, production) are **sub-tabs**, not stacked down the page.
  3. **Compare:** 2–3 players side by side (the comparison cards below).
  4. **Situations:** one player's numbers across every game situation and opponent filter in one compact table,
     with possession counts, so a GM can see where he holds up and where he doesn't.
  5. **How to Read This:** plain-English definitions of every metric and filter, and a short methodology note.
- **Filters live in a sidebar** shared by all tabs, so the selection carries over when switching tabs. Season, team and
  player role are always visible. Situation, opponent and lineup filters sit under a collapsible "Game context" section.
- **Sensible defaults:** latest season, bench-eligible players, all situations, garbage time excluded.
- **No walls of numbers:** at most ~10 metrics visible at once. Everything else sits behind "More" expanders or tooltips.
- **Show the active filters** as a short line at the top of each tab (e.g. "2025-26 · Clutch: trailing · vs. majority starters").
- **Consistent design:** the same colors, labels and number formats on every tab. No chart without a one-line title saying what it shows.

### Main view — the one sharp thing (Bench Rankings tab)
- Ranked LBV chart of bench-eligible players, filterable. Clicking a player opens their Player Profile tab.
- **Until LBV exists (demo after Phase 2):** show a raw on/off table instead, titled
  **"Preliminary: raw on/off, not adjusted for opponents,"** with offense, defense and net on/off plus a column for the
  **share of minutes vs. opposing starters** (3+ starters on the floor), so the opponent bias is visible next to every number.

### Comparison cards (Compare tab, 2–3 players side by side)
Each card has 8–10 metrics on its face; the rest sit behind a "More" toggle.
1. **Headline:** LBV, a one-line verdict, minutes, bench %.
2. **Does the team win when he plays?** On/off and lineup-adjusted impact, each split into offense, defense, and net (section 6.3).
3. **Does he hold up when it matters?** Clutch vs. non-clutch net, high- vs. low-leverage.
4. **Does he hold up against good teams/starters?** By opponent defense tier, by opposing starters on the floor.
5. **How does he produce?** Scoring efficiency, creation (unassisted share), playmaking, defense events (section 6.4).
- Percentile bars rank against **bench-eligible peers** (toggle: vs. starters, for the comparison story).
- Plain labels, e.g. "Scoring efficiency vs. league" instead of "rTS%". Add a tooltip with the exact definition.
- Colors must be readable without relying on red/green alone.

### Filters
Season or season range · team · player role (bench-eligible / starters / all players) · bench-% cutoff (slider, default 50%) ·
minimum minutes · game situation (section 6.1) · opponent lineup · opponent defense · own lineup (section 6.2).
Every filter applies to **every player**, not only bench-eligible players. How filtering works is in section 6.0.

## 5. Feature priority
- **Must:** phases 1–6, tabbed layout (section 4), main LBV view, comparison cards, all section 6 filters, on/off (raw + lineup-adjusted),
  and the Must efficiency metrics in section 6.4.
- **Should:** starter-baseline comparison ("this reserve's high-leverage net beats Team X's starter"), playoff lens
  (does value hold up in the playoffs?), stability-check chart for the deck, the Should metrics in section 6.4.
- **Nice:** lineup pairings (best partners for each reserve), rough role tags inferred from shot/assist/rebound profile
  (no external positions), CSV export.
- **Cut first if short on time:** Nice → Should. Never cut validation checks.

## 6. My specs **[WILL]**

### 6.0 How filtering works (applies to every filter below)
Filtering raw possessions live is too slow and too large for Streamlit Cloud with 12 seasons of data
(roughly 2.5 million possessions × 10 players). So:
- The pipeline precomputes one **filter table** of additive counts (possessions, points for/against, FGA, FGM, 3PA, 3PM,
  FTA, FTM, AST, TOV, OREB, DREB, STL, BLK, PF, minutes, etc.) keyed by:
  **player · team · season · situation · opponent lineup · opponent defense · own lineup**.
- Every filter is **single-select with an "All" option**. Options that overlap (e.g. home and back-to-back) are computed
  as separate slices, so they can't be combined with each other. That's what keeps the table small.
- The app sums counts across the selected seasons and computes every rate (ratings, TS%, USG%, etc.) from the sums.
  Never average rates across rows.
- Split the filter table into **one file per season**. The app loads only the seasons selected. Keep each file well under 50 MB.
- Raw on/off and every efficiency metric work under any filter combination. Lineup-adjusted impact (RAPM) is precomputed
  for fixed contexts only (section 6.3).

### 6.1 Game-situation filter (single-select)
Garbage time (WP <3% or >97% in the 4th/OT) is **excluded from every option except "All, including garbage time."**

| Option | Definition |
|---|---|
| **All** | Every possession except garbage time |
| **All, including garbage time** | Every possession |
| **Clutch: leading or tied** | Last 5:00 of the 4th quarter or OT, margin ≤5 (NBA's standard definition), team ahead or tied |
| **Clutch: trailing** | Same window, team behind |
| **High leverage** | Top 20% of possessions by leverage from the WP model (any time in the game) |
| **Bench-unit stretch** | First 6:00 of the 2nd and 4th quarters, when most second units play |
| **Trailing 10+ mid-game** | Periods 2–3, team trailing by 10 or more |
| **Leading 10+ mid-game** | Periods 2–3, team leading by 10 or more |
| **After an opponent run** | The next 3 possessions after the opponent scores 8+ unanswered points |
| **Home** / **Away** | From the home/away team columns |
| **Back-to-back** | Second game of a back-to-back (from game dates) |

### 6.2 Opponent and lineup filters (each single-select)
| Filter | Options |
|---|---|
| **Opponent lineup** | All · majority starters (3–5 of that game's starters on the floor) · mixed (1–2) · all-bench (0) |
| **Opponent defense** | All · top-10 team defense · middle-10 · bottom-10 (by season DRtg, leaving out games against the player's own team) · strong defenders on the floor · weak defenders on the floor |
| **Own lineup** | All · with 3+ starters · with 1–2 starters · all-bench lineup (counts exclude the player himself) |

- "Strong / weak defenders on the floor" = the average defensive RAPM of the 5 opponents on the floor is in the top / bottom
  quartile. Use each opponent's **previous-season** defensive RAPM so the filter doesn't depend on the same data it's
  filtering (fall back to same-season for the first season in the data).

### 6.3 On/off impact
For every player, under any filter combination:
- **Raw on/off:** team ORtg, DRtg and net rating with him on vs. off, and the differences (offense, defense, net).
- **Share of minutes vs. opposing starters:** shown on every card, since it explains gaps between raw and adjusted numbers.

Lineup-adjusted (fixed contexts only):
- **RAPM split into offense, defense and net.** This adjusts for teammates and opponents. Show it next to raw on/off so a GM
  can see when raw numbers are inflated by playing against benches.
- RAPM is too heavy to re-fit for every filter click, so precompute it per season for four contexts: **overall**,
  **high leverage**, **vs. majority-starter lineups**, and **vs. all-bench lineups**. Label which context each adjusted number comes from.

### 6.4 Efficiency and production metrics
All of these come from play-by-play only. Use per-100 or per-75 possessions, never per game.

**Must**
- **Shooting:** TS%, eFG%, relative TS% (TS% minus that season's league average), 3PA rate, FT rate.
- **Shot zones:** FG% and points per shot at the rim / short mid-range / long mid-range / corner 3 / above-the-break 3
  (from `shot_distance` and `area`/`area_detail`).
- **Assisted vs. unassisted:** share of made shots that were assisted, and efficiency on each (self-creation).
- **Usage and creation:** USG%, points per 75, assists per 75, AST%, TOV%, AST/TOV.
- **Usage and efficiency side by side:** relative TS% next to USG%, to answer "does his efficiency hold up if his role grows?"
- **Rebounding and defense:** ORB%, DRB%, STL%, BLK%, foul rate, charges drawn.

**Should**
- **Box Creation** and **Offensive Load** (Ben Taylor's public formulas; cite them in the methodology).
- **Luck-adjusted RAPM:** swap opponent free throw and 3-point makes for their expected values.
- **Impact relative to opportunity:** lineup-adjusted impact vs. minutes played. Without salary data, this is the
  "undervalued" signal: strong impact on few minutes points to a player his coach is under-using.

**Don't build:** PER, Win Shares, VORP (they reward minutes played, which works against finding under-used players),
proprietary metrics (EPM, LEBRON, DARKO, RPM, RAPTOR), and anything that needs tracking data.

### 6.5 Small-sample safeguards (apply to everything above)
- Show the possession count next to every split, and grey out results under a minimum (set in config, e.g. 50 possessions).
- Shrink small samples toward the player's overall number, and show an uncertainty range on the headline metric.
- A "diamond in the rough" must clear a minimum-minutes bar so the list isn't full of small-sample flukes.

### 6.6 Using 12 seasons of data (2014-15 through 2025-26)
- **Seasons:** set in `src/config.py`: 2014-15 through 2025-26. Every step must work for any season list.
- **Profile every season's raw file first** and report any differences from the quirks in CLAUDE.md before processing it.
- **Era adjustment:** every "vs. league" metric (relative TS%, percentiles, opponent tiers, replacement level) is computed
  **within its own season**, never across all seasons combined.
- **2019-20 and 2020-21** count everywhere: RAPM, on/off, efficiency, filters and the dashboard. The only exception is
  the **WP model's training set**, because home-court advantage nearly disappeared:
  - **2019-20:** leave out games played **July 2020 or later** (the bubble restart on a neutral court). Games before July train the model normally.
  - **2020-21:** leave out the whole season (mostly empty arenas).
  - The trained model is still **applied** to these games, so they get leverage values like every other season.
  - Flag both seasons in the data so the dashboard can exclude them if a user wants. They're included by default.
- **RAPM across seasons:** fit each season with the previous season's estimate as the prior, so the seasons give a stable
  chain of estimates. The time decay in Phase 4 makes older seasons count very little toward current ratings.
- **Stability check:** run it on every pair of consecutive seasons, not just 2024-25 → 2025-26.
- **Processing:** process and save one season at a time, and skip seasons already processed unless their raw file changed.

### 6.7 Player identity (seasons without real player IDs)
Some raw files store only names (2023-24 has no IDs anywhere; 2025-26 has `"<id>/<name>"`). Name-based IDs are allowed
with these safeguards:
- **Real IDs win.** If a player appears in any season that has real IDs, every season uses that real ID for him.
- **Name-based IDs** for everyone else: a stable key from the normalized name (accents, punctuation and case removed),
  prefixed so it can never collide with a real numeric ID (e.g. `N:craig porter`).
- **Alias table** (`src/player_aliases.csv`, hand-maintained, committed): maps name variants to one player, e.g.
  Enes Kanter → Enes Freedom, Jr./II/III suffix added or dropped. Example inside one season: 2023-24 lists
  "Craig Porter" (Oct 28–Nov 25) and "Craig Porter Jr." (Nov 28 on) for the same player.
- **Same name, two players in one season:** split by team. A name that is on the floor for two different teams on the
  same date, or on both sides of one game, is two players, not a trade.
- **Report for review:** `data/processed/identity_report.csv` lists every alias applied, every suspected collision,
  every name that matched no real ID, and every name that changed teams, for a human to check before the data is used.

## 7. Open questions for the team meeting
- Confirm the decision statement and primary user (section 1).
- Confirm the headline metric and its name (section 2).
- Replacement-level definition.
- Streamlit vs. another framework.
- Who owns the pipeline, the dashboard, and the deck.

## 8. Timeline (repo locks Thu 12:00 noon PT)
- **Tue night:** Phases 1–2 on 2023-24.
- **Wed:** Phases 3–5 on 2023-24, then run all seasons. Freeze the metric list by Wed evening.
- **Thu morning:** Phase 6, deploy, final check of the live link, and the deck uploaded by noon.