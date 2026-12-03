# LBV build: code

Run from this folder with `BENCH_WORK=/path/to/work` (the folder that holds `out/nba_pbp_2014_2026.db` and `lbv/`).
Needs numpy, pandas, scipy, scikit-learn. Peak memory about 2 GB; the whole chain takes about 15 minutes on 2 CPUs
without the optional bootstrap (about 45 minutes more with it).

| Order | Script | What it does | Writes |
|---|---|---|---|
| 0 | `common.py` | Paths and every tunable threshold (bench cutoffs, garbage/clutch definitions, lambda grid, decay weights, shrinkage settings) | n/a |
| 1 | `01_possessions.py [season ...]` | Play-by-play to possessions (Will's rules), player-game minutes, starters; data checks | `lbv/tmp/poss_<season>.pkl` |
| 2 | `02_wp_leverage.py` | Win-probability model (pooled, bubble and 2020-21 left out of training), leverage, garbage/clutch/high-leverage flags | `lbv/tmp/ctx_<season>.pkl`, `out/wp_model.json` |
| 3 | `03_rapm.py [--boot N]` | RAPM chain (3-season decay, previous-season prior), lambda by CV, posterior covariance | `lbv/tmp/rapm.pkl`, `out/lambda_cv.csv` |
| 3b | `03b_bootstrap.py [100]` | Optional: Will's game-bootstrap of RAPM for a second LBV range | `lbv/tmp/boot_<season>.pkl` |
| 3c | `03c_single_season_check.py` | Optional: CV error of the chain vs a single-season RAPM on the same 2023-24 folds | `out/rapm_chain_vs_single_2023_24.json` |
| 4 | `04_slices.py [season ...]` | Roles, defense tiers, LBV inputs, per-possession residual sums by situation and coach cell | `lbv/tmp/slices_<season>.pkl` |
| 5 | `05_lbv_outputs.py` | Replacement level, LBV and ranges, k per situation, shrunk situational scores, coach cells, validation | `out/*.csv`, `out/validation.json` |
| 6 | `06_compare_will.py` | Optional: 2023-24 cross-check against Will's tables (`WILL_REPO`, needs pyarrow) | `out/compare_will_2023_24.json` |

```
export BENCH_WORK=/path/to/work
python3 01_possessions.py && python3 02_wp_leverage.py && python3 03_rapm.py && python3 03b_bootstrap.py 100 \
  && python3 04_slices.py && python3 05_lbv_outputs.py && python3 06_compare_will.py
```

Step 5 reads the bootstrap files if they exist and then adds `lbv_lo_boot` / `lbv_hi_boot`; without them those two
columns are simply absent. Methodology and validation results: [`docs/METHODS_LBV.md`](../../docs/METHODS_LBV.md).
