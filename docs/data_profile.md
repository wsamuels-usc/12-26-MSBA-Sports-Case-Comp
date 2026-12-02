# Raw data profile, by season

CLAUDE.md's "Raw data format" and "Known quirks" describe the **2025-26** file. Every other season is profiled before
processing (SPEC 6.6), and its differences are recorded here. `src/clean.py` maps every season into one common schema,
so later phases never branch on season.

## 2023-24 (`2023-2024_combined_stats.csv.gz`)

**Shape:** 607,408 rows, 44 columns, 1,319 games (1,230 regular season · 82 playoffs · 6 play-in · 1 Cup final).

| Topic | 2025-26 (CLAUDE.md) | 2023-24 | How the pipeline handles it |
|---|---|---|---|
| Columns | 53 | 44: no player ids, `team_possession`, `area`, `area_detail` | Common schema; missing fields derived (below) |
| `player` | `"<id>/<name>"` | Name only; no ids anywhere; names are ASCII ("Jokic") | Name-based ids with safeguards (SPEC 6.7) |
| game_id zeros | 7 games missing | **All** games missing leading zeros | `zfill(10)`; phase from prefix |
| Dates | Some `M/D/YYYY` | 3 games use `M/D/YYYY` | `format="mixed"` |
| Event types | incl. steal, block, heave, end of game | No steal/block/heave/end-of-game events. Steals and blocks only as columns on turnover/shot rows. 2,790 rows have a blank event type (83 are violations: lane, goaltending, kicked ball); none score | Blank → `unknown`; steals/blocks read from columns |
| Null lineup slots | ~111k substitution rows | 27 rows in 8 games, at period edges, various event types, all zero duration | Skipped (`lineup_ok = False`) |
| Lineup on substitution rows | In-between state | Lineup **after** the substitution | Each row keeps its own lineup |
| Lineup on free throws after a sub | Must be reassigned (quirk 9) | Already the lineup **at the time of the foul** (10,510 of 10,607 stoppages) | Each row keeps its own lineup; never forward-filled |
| Repeated `play_id` / ordering | Repeats; 1 bad row | No repeats; no out-of-order rows | Stable sort kept anyway |
| `"undefined"` player | Team technicals/ejections | Not present; team events have a blank player | `team_event` flag |
| Rebound `type` | offensive / defensive | `rebound offensive`, `rebound defensive`, `team rebound`. 8,960 unlabeled team rebounds (95% after a missed non-final FT); 11,861 more team rebounds carry a label | `reb_side` from label, or from the team of the last miss; `reb_dead_ball` after a missed non-final FT |
| Free throws | `num`/`outof` | Same; technical FTs coded "1 of 1" (1,544) | `ft_kind`; only regular trips' last FT ends a possession |
| Shot zones | `area`, `area_detail` | Absent; `original_x/y` has 1,271 literal `"None"` | Zones from distance + coordinates (corner 3 = \|x\| ≥ 220 and y ≤ 92: 25.9% of 3PA) |
| 3-pointers | — | `type` misses 30 threes | `is_three` from "3PT" in description or 3 points scored |
| `possession` column | — | Player who got a jump-ball tip (not team possession); `team` unreliable on jump-ball rows | Not used for possession logic |
| Name variants | — | "Craig Porter" (to Nov 25) and "Craig Porter Jr." (from Nov 28) are one player | `src/player_aliases.csv` |

### Time attribution
`play_length` equals the time since the previous event in 100% of rows. A row's lineup is the five-on-five on court
during that time, so each row's `play_length` is credited to its own lineup ("backward" attribution). The alternative
(crediting the time until the next event) would give 10,297 live-play stretches to the stale pre-substitution lineup
that free-throw rows carry.

### Validation (Phase 1)
| Check | Result |
|---|---|
| Regular-season games | 1,230; every team 82 |
| Team minutes = 240 (+25 per OT) | 2,638 / 2,638 team-games exact |
| Points from events = final score | 1,319 / 1,319 games |
| Five starters per team-game | 2,638 / 2,638 |
| Lineup ids complete, nobody on both teams | 0 missing, 0 conflicts |

### Validation (Phase 2)
| Check | Result |
|---|---|
| Possessions per team-game (event count) | 98.7 on average; team averages 95.0–102.2 |
| Event count vs CLAUDE.md formula (FGA + 0.44·FTA − player OREB + TOV) | r = 0.938; formula 2.5% higher |
| Event count vs formula also subtracting live **team** offensive rebounds (3.4 per team-game) | r = 0.972; every team-season within 1.3% |
| Possession points = final score | 2,638 / 2,638 team-games |
| Same team on offense twice in a row | 0.15% of possessions |
| Stints cover game time, points, possessions | exact in all 1,319 games |
| Team DRtg (event method) | Best MIN 109.5, ORL 111.8, BOS 112.0, OKC 112.1, MIA 112.7; worst UTA 120.6, WAS 120.5, CHA 120.5, ATL 119.6, TOR 119.2. Rank corr with formula method 0.984 |
| Opposing starters faced | bench 2.32 vs starters 3.72 on average; 21% vs 62% of possessions against 4+ starters |

**Why the CLAUDE.md formula runs high:** it subtracts only player-credited offensive rebounds. A live-ball *team*
offensive rebound (a miss knocked out of bounds by the defense) also keeps the possession alive. Subtracting those
closes the gap to ~1%; the rest is end-of-period possessions, which the formula doesn't count.

### Player identity
572 players (573 raw names; one alias). No same-name collisions (no name on two teams on one date). 78 players changed
teams (7 played for 3+). No 2023-24 player has a real id yet: they link to real ids once a season with ids is
processed and 2023-24 is rebuilt with `python -m src.pipeline --force`. Full list: `data/processed/2023-24/identity_report.csv`.
