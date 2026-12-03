"""Step 6 (optional). Cross-check 2023-24 against Will's published tables (branch `will`, cloned to $WILL_REPO,
default /tmp/will; needs pyarrow). His RAPM there is single-season with prior 0, so RAPM/LBV should be close, not equal;
roles, possessions and leverage should match almost exactly. Writes out/compare_will_2023_24.json."""
import json, os
import pandas as pd
from common import *

if __name__ == "__main__":
    d = os.path.join(os.environ.get("WILL_REPO", "/tmp/will"), "data", "processed", "2023-24")
    w = pd.read_parquet(os.path.join(d, "player_metrics.parquet")).rename(columns={"display_name": "player"})
    ctx = pd.read_parquet(os.path.join(d, "possession_context.parquet")); mine_ctx = load("ctx_2023-24.pkl")
    m = pd.read_csv(os.path.join(OUT, "lbv_players.csv")); m = m[m.season == "2023-24"]
    j = m.merge(w, on=["player", "team"], suffixes=("", "_w")); jb = j[j.bench_eligible == 1]
    out = {"rows_mine_100min": int(len(m)), "rows_matched": int(len(j)), "bench_eligible_mine": int(m.bench_eligible.sum()), "bench_group_will": int((w.group == "bench").sum()),
           "possessions_mine": int(len(mine_ctx)), "possessions_will": int(len(ctx)),
           "leverage_corr_possession_level": float(pd.Series(mine_ctx.lev.values).corr(pd.Series(ctx.sort_values("poss_id").leverage.values))) if len(ctx) == len(mine_ctx) else None,
           "clutch_mean_leverage": {"mine": float(mine_ctx.lev[mine_ctx.clutch].mean()), "will": float(ctx.leverage[ctx.clutch].mean())},
           "garbage_share": {"mine": float(mine_ctx.garbage.mean()), "will": float(ctx.garbage.mean())}}
    for a, b in [("gp", "GP"), ("mpg", "MPG"), ("bench_pct", "bench_pct_w"), ("poss_off", "judged_poss_o"), ("lev_off", "lev_o"), ("lev_def", "lev_d"),
                 ("o", "rapm_o"), ("d", "rapm_d"), ("net", "rapm_net"), ("lbv100", "over_repl_100"), ("lbv", "lbv_w")]:
        out[f"{a}_vs_{b}"] = {"corr": round(float(j[a].corr(j[b])), 4), "mean_abs_diff": round(float((j[a] - j[b]).abs().mean()), 3), "sd_mine": round(float(j[a].std()), 2), "sd_will": round(float(j[b].std()), 2)}
    out["bench_only"] = {"lbv_corr": float(jb.lbv.corr(jb.lbv_w)), "lbv_spearman": float(jb.lbv.corr(jb.lbv_w, method="spearman")), "lbv100_corr": float(jb.lbv100.corr(jb.over_repl_100)),
                         "top10_overlap": len(set(jb.nlargest(10, "lbv").player) & set(jb.nlargest(10, "lbv_w").player)),
                         "median_interval_width_mine": float((jb.lbv_hi - jb.lbv_lo).median()), "median_interval_width_mine_bootstrap": float((jb.lbv_hi_boot - jb.lbv_lo_boot).median()) if "lbv_hi_boot" in jb else None,
                         "median_interval_width_will_bootstrap": float((jb.lbv_hi_w - jb.lbv_lo_w).median())}
    json.dump(out, open(os.path.join(OUT, "compare_will_2023_24.json"), "w"), indent=1); print(json.dumps(out, indent=1))
