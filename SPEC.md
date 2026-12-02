# SPEC.md — What to build

Rules and data facts are in `CLAUDE.md`. This file covers **what** to build and **in what order**.
Sections marked **[WILL]** / **[TEAM]** are still open. When the plan changes, update this file, not just the chat.

---

## 1. The decision this tool supports
**[TEAM — confirm or replace]** Draft:
> "Which reserve should we trust in high-leverage minutes, and against which kinds of opponents?"

Primary user: **[TEAM]** coach / GM / analytics staff.

## 2. The "one sharp thing"
**[TEAM — confirm]** Draft headline metric, working name **Leverage-Weighted Bench Value (LBV)**:
- Impact = multi-season RAPM (offense + defense), per 100 possessions, opponent-adjusted by design.
- Value = (impact − replacement level) × possessions played off the bench, **weighted by leverage**
  (clutch/close minutes count more, garbage time counts ~0).
- One-line verdict per player, e.g. "+3.1 per 100 over replacement; strongest in close 4th quarters."

## 3. Build phases (each has a "done when")

### Phase 1 — Clean (Must)
- Load each season, apply every fix in CLAUDE.md "Known quirks," and write `events_clean.parquet`.
- Build `player_games` with player_id, team, season, phase, started, minutes, and bench flag.
- Build `player_roles` (per player-team-season) with GP, GS, bench %, MPG, and bench-eligible flag.
- **Done when:** team minutes = 240/game (+OT), game counts = 1,230 RS per season, final scores match.

### Phase 2 — Possessions & stints (Must)
- Possession table: offense team, defense team, 10 players on court, points, start/end time,
  game state at the start (margin, seconds left, period), and the FT-at-time-of-foul rule.
- Stint table: continuous stretches with the same 10 players (duration, possessions, points for/against).
- Team ratings per season (ORtg, DRtg, Net, Pace), computed leaving out each team's own games for opponent tiers.
- **Done when:** possessions ≈ 95–110 per team-game, formula vs. event counts agree, and the DRtg ranking passes the sanity check.

### Phase 3 — Context model (Must)
- Win-probability model: logistic regression on score margin, seconds remaining, possession, home,
  and margin × time interaction. Train on regular-season games from the working seasons. Report a calibration
  plot and Brier score in `docs/methodology.md`.
- Tag each possession with WP, **leverage** (expected |ΔWP| of the possession, scaled so the average = 1),
  clutch flag, garbage-time flag (WP <3% or >97% in the 4th/OT), opponent defense tier
  (elite / good / average / poor), and opposing starters on the floor (0–2 / 3 / 4–5).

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

### Main view — the one sharp thing
- Ranked LBV chart of bench-eligible players, filterable. Clicking a player opens their card.

### Comparison cards (2–3 players side by side)
Each card has 8–10 metrics on its face; the rest sit behind a "More" toggle.
1. **Headline:** LBV, a one-line verdict, minutes, bench %.
2. **Does the team win when he plays?** RAPM (off / def), on-off net.
3. **Does he hold up when it matters?** Clutch vs. non-clutch net, high- vs. low-leverage.
4. **Does he hold up against good teams/starters?** By opponent defense tier, by opposing starters on the floor.
5. **How does he produce?** Scoring efficiency, creation (unassisted share), playmaking, defense events.
- Percentile bars rank against **bench-eligible peers** (toggle: vs. starters, for the comparison story).
- Plain labels, e.g. "Scoring efficiency vs. league" instead of "rTS%". Add a tooltip with the exact definition.
- Colors must be readable without relying on red/green alone.

### Filters
Season · team · bench-% cutoff (slider, default 50%) · minimum minutes · game situation (all / clutch / close /
exclude garbage time) · opponent defense tier · opposing starters on the floor.

## 5. Feature priority
- **Must:** phases 1–6, main LBV view, comparison cards, core filters.
- **Should:** starter-baseline comparison ("this reserve's high-leverage net beats Team X's starter"), playoff lens
  (does value hold up in the playoffs?), stability-check chart for the deck.
- **Nice:** lineup pairings (best partners for each reserve), rough role tags inferred from shot/assist/rebound profile
  (no external positions), CSV export.
- **Cut first if short on time:** Nice → Should. Never cut validation checks.

## 6. My specs **[WILL — add here]**
-
-
-

## 7. Open questions for the team meeting
- Confirm the decision statement and primary user (section 1).
- Confirm the headline metric and its name (section 2).
- Replacement-level definition.
- Streamlit vs. another framework.
- Who owns the pipeline, the dashboard, and the deck.

## 8. Timeline (repo locks Thu 12:00 noon PT)
- **Tue night:** Phases 1–2.
- **Wed:** Phases 3–5. Freeze the metric list by Wed evening.
- **Thu morning:** Phase 6, deploy, final check of the live link, and the deck uploaded by noon.
