#!/usr/bin/env bash
# Rebuild data/ from the raw play-by-play CSV (any season in the same format).
# Usage: put the CSV in raw/ (or set PBP_CSV), then:  bash run_pipeline.sh
set -euo pipefail
export PBP_CSV="${PBP_CSV:-raw/2023-2024_combined_stats.csv}"
mkdir -p work data
python src/build.py            # lineups -> possessions -> win probability -> leverage -> stints   (~2 min)
python src/run_rapm.py         # choose the ridge penalty by game-grouped cross-validation
python src/fit_players.py      # offense / defense impact with uncertainty (standard + leverage-weighted)
python src/export_app_data.py  # compact tables the app reads: data/players.csv, rosters.csv, meta.json
