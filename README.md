# Sixth Man Advantage

An interactive tool for NBA GMs and coaches to judge the true value of bench players: how the team does with them
on the floor, in which situations, against which kinds of lineups, and how they produce. Built only from the
organizers' play-by-play files. USC MSBA Sports Analytics Case Competition.

**Status:** demo on one season (2023-24). Phases 1-4 are done and the dashboard shows their results: the LBV
ranking with ranges and one-line verdicts, lineup-adjusted impact (RAPM) next to raw on/off, game-situation filters
from our own win-probability model, shrunk situational splits, and a stability check. Multi-season features are
listed in [`docs/multi_season_features.md`](docs/multi_season_features.md).
Methods: [`docs/methodology.md`](docs/methodology.md) · plan: [`SPEC.md`](SPEC.md) · project rules: [`CLAUDE.md`](CLAUDE.md) · data notes: [`docs/data_profile.md`](docs/data_profile.md).

## Run the dashboard (no raw data needed)
The processed tables the app reads are committed in `data/processed/`.

```bash
# Python 3.11+
python3.11 -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.11 .venv
pip install -r requirements.txt
streamlit run app/app.py
```

**Hosting on Streamlit Community Cloud:** share.streamlit.io → *New app* → this repository, branch `will`
(later `main`), main file `app/app.py`, Python 3.11.

## Rebuild the data from raw files
1. Put the organizers' files in `data/raw/` as `YYYY-YYYY_combined_stats.csv.gz` (gitignored; read compressed).
2. Choose seasons in `src/config.py` (`SEASONS`).
3. Run the pipeline. It validates every phase and stops on a failed check:
   ```bash
   python -m src.pipeline            # add --force to rebuild unchanged seasons
   pytest -q                         # the same validation checks, plus app smoke tests
   ```

| Step | Module | Output (per season, `data/processed/<season>/`) |
|---|---|---|
| Phase 1: clean, player ids, roles | `src/clean.py`, `src/identity.py`, `src/roles.py` | `events_clean` (ignored), `players`, `player_games`, `player_roles`, `identity_report.csv` |
| Phase 2: possessions, stints, ratings | `src/possessions.py`, `src/stints.py`, `src/ratings.py` | `possessions`, `stints`, `team_games`, `team_ratings`, `opponent_tiers` |
| Phase 3: WP model, leverage, game situations | `src/wp_model.py`, `src/situations.py` | `possession_context`; `data/processed/wp_model.json`; `docs/figures/wp_calibration.png` |
| Phase 4: RAPM, LBV, splits, stability | `src/rapm.py`, `src/metrics.py`, `src/stability.py` | `rapm`, `rapm_boot`, `rapm_log.json`, `player_splits`, `lbv_inputs`, `player_metrics`, `stability.csv` |
| App table (SPEC 6.0), built last in Phase 4 | `src/filter_table.py` | `filter_table` |
| Metric formulas | `src/rates.py` | used by the app |

Player names that change (e.g. Jr. suffixes, renames) go in `src/player_aliases.csv`; review
`identity_report.csv` after each new season.
