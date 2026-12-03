"""Step 5. Replacement level, LBV with uncertainty, situational scores (k by split-half, hierarchical shrinkage,
3-season pooling), coach-tab cells, validation numbers. Writes the CSV deliverables in out/ and out/validation.json.

Situational score (SITUATIONAL_LBV sections 2-4), each side separately, for a player-team-season and a slice node:
    raw(node)   = 100 * mean per-possession residual in the node            (per 100; his own level, other nine removed)
    delta(node) = raw(node) - raw(All)                                       (how the node differs from his own All level)
    All:   score = RAPM + w * (raw(All) - RAPM)
    other: theta(node) = theta(parent) + w * (delta(node) - theta(parent)),  score = score(All) + theta(node)
    w = n / (n + k),  SE = 100 * sigma / sqrt(n + k)
which is the doc's score = (n*raw + k*prior)/(n + k) with prior = the parent's score, after re-basing each player's
residual level so that his All-situations level equals his All score (the re-basing removes errors in the other
nine's ratings that are common to all his possessions, so only a situation-specific difference can move a slice).
k per node type: split-half (odd/even team games) reliability of the node's deviation from its parent, bench-eligible
player-season-sides with >= 100 possessions in the node: r = 2 r_half/(1 + r_half), k = n_bar (1 - r)/r.
Ladder: single season if w >= 0.5; otherwise pool the node's deviations over this season and the player's two previous
seasons (weights 1 / 0.5 / 0.25) -> ladder = 'pooled3'. Flags: ok (w >= 0.5), limited (0.25-0.5), thin (< 0.25 or n < 50).
"""
import json, importlib
import numpy as np, pandas as pd
from common import *
S4 = importlib.import_module("04_slices")
SITS, TIERS, TIME_B, SCORE_B = S4.SITS, S4.TIERS, S4.TIME_B, S4.SCORE_B
PK = ["player", "team", "season", "side"]
VAL = {}


# ------------------------------------------------------------------------------------------------ LBV
def lbv_table(sl, rapm, boots):
    out, repl_rows = [], []
    for s in SEASONS:
        R = rapm[s]; k = len(R["players"]); pos = {p: i for i, p in enumerate(R["players"])}
        roles = sl[s]["roles"].copy(); li = sl[s]["lbvin"]
        roles = roles[roles.player.isin(pos)].reset_index(drop=True)   # (a handful of players only ever appear in garbage time: no RAPM)
        tot = li.groupby(["player", "team"])[["poss_off", "poss_def"]].sum().rename(columns={"poss_off": "tp_off", "poss_def": "tp_def"})
        bench = li[li.role == "bench"].set_index(["player", "team"])[["poss_off", "poss_def", "lev_off", "lev_def"]]
        allr = li.groupby(["player", "team"])[["poss_off", "poss_def", "lev_off", "lev_def"]].sum()
        roles = roles.join(tot, on=["player", "team"])
        idx = pd.MultiIndex.from_frame(roles[["player", "team"]])
        J = np.where((roles.bench_eligible == 1).values[:, None], bench.reindex(idx).fillna(0).values, allr.reindex(idx).fillna(0).values)
        roles[["poss_off", "poss_def", "lev_off", "lev_def"]] = J
        pi = roles.player.map(pos).values
        roles["o"] = R["o"][pi]; roles["d"] = R["d"][pi]; roles["net"] = roles.o + roles.d
        cov = R["cov"].astype(float); dg = np.diag(cov)
        roles["sd_o"] = np.sqrt(dg[pi]); roles["sd_d"] = np.sqrt(dg[k + pi]); roles["sd_net"] = np.sqrt(dg[pi] + dg[k + pi] - 2 * cov[pi, k + pi])
        # replacement level: possession-weighted mean RAPM of players outside their team's top 9 by minutes
        rp = roles[roles.min_rank > REPLACEMENT_TOP_N]
        a = np.zeros(k); np.add.at(a, rp.player.map(pos).values, rp.tp_off.values); a /= a.sum()
        b = np.zeros(k); np.add.at(b, rp.player.map(pos).values, rp.tp_def.values); b /= b.sum()
        ro, rd = float(a @ R["o"]), float(b @ R["d"])
        allp = roles.tp_off.values / roles.tp_off.sum()
        repl_rows.append({"season": s, "repl_o": ro, "repl_d": rd, "repl_net": ro + rd, "n_players": int(len(rp)), "n_distinct_players": int(rp.player.nunique()),
                          "lg_mean_o": float((roles.o * roles.tp_off).sum() / roles.tp_off.sum()), "lg_mean_d": float((roles.d * roles.tp_def).sum() / roles.tp_def.sum()),
                          "rapm_lambda": R["lambda"], "home_per100": R["home"], "bubble_or_empty_arena_flag": int(s in ("2019-20", "2020-21"))})
        roles["repl_o"] = ro; roles["repl_d"] = rd
        Lo, Ld = roles.lev_off.values, roles.lev_def.values
        roles["lbv"] = ((roles.o - ro) * Lo + (roles.d - rd) * Ld) / 100
        roles["lbv100"] = roles.net - (ro + rd)
        # posterior sd of LBV: LBV is linear in the coefficient vector [off coefs, def coefs (= -d)], replacement included
        n = len(roles); C = np.zeros((n, 2 * k))
        C[np.arange(n), pi] += Lo; C[:, :k] -= Lo[:, None] * a[None, :]
        C[np.arange(n), k + pi] -= Ld; C[:, k:] += Ld[:, None] * b[None, :]
        C /= 100
        roles["sd_lbv"] = np.sqrt(np.einsum("ij,ij->i", C @ cov, C))
        roles["lbv_lo"] = roles.lbv - Z80 * roles.sd_lbv; roles["lbv_hi"] = roles.lbv + Z80 * roles.sd_lbv
        C1 = np.zeros((n, 2 * k)); C1[np.arange(n), pi] += 1; C1[:, :k] -= a[None, :]; C1[np.arange(n), k + pi] -= 1; C1[:, k:] += b[None, :]
        roles["sd_lbv100"] = np.sqrt(np.einsum("ij,ij->i", C1 @ cov, C1))
        if s in boots:   # Will's game-bootstrap range (sampling noise only), replacement recomputed in every draw
            Bt = boots[s]; O, D = Bt["o"].astype(float), Bt["d"].astype(float)
            draws = ((O[:, pi] - (O @ a)[:, None]) * Lo[None, :] + (D[:, pi] - (D @ b)[:, None]) * Ld[None, :]) / 100
            ctr = roles.lbv.values - draws.mean(0)      # re-centre on the point estimate
            roles["lbv_lo_boot"], roles["lbv_hi_boot"] = np.percentile(draws, 10, axis=0) + ctr, np.percentile(draws, 90, axis=0) + ctr
            roles["sd_lbv_boot"] = draws.std(0)
        roles["interval_level"] = INTERVAL_LEVEL
        out.append(roles)
    L = pd.concat(out, ignore_index=True)
    return L, pd.DataFrame(repl_rows)


# ------------------------------------------------------------------------------------------------ situational machinery
def node_sums(df, base, judged, node_cols):
    """Sum slice rows over each player's judged games. Returns {node: {'full'|0|1: DataFrame[n,s1,s2,lev] indexed like base}}."""
    d = df.merge(judged, on=["player", "team", "season"])
    d = d[(d.judged_on == "all") | (d.role == "bench")]
    res = {}
    g = d.groupby(PK + node_cols + ["parity"], observed=True)[["n", "s1", "s2", "lev"]].sum().reset_index()
    for node, grp in g.groupby(node_cols if len(node_cols) > 1 else node_cols[0], observed=True):
        h = {par: x.set_index(PK)[["n", "s1", "s2", "lev"]].reindex(base).fillna(0) for par, x in grp.groupby("parity")}
        for par in (0, 1):
            h.setdefault(par, pd.DataFrame(0.0, index=base, columns=["n", "s1", "s2", "lev"]))
        h["full"] = h[0] + h[1]
        res[node] = h
    return res


def add_nodes(a, b):
    return {key: a[key] + b[key] for key in ("full", 0, 1)}


def raw_of(t, own):
    """Per-100 raw level = 100 * mean base residual + his own rating used in the expectation. NaN where n = 0."""
    return 100 * t.s1 / t.n.where(t.n > 0) + own


def estimate_k(nodes, group, parent_of, own, rapm_ser, bench_mask, label):
    """Split-half r and k for a group of nodes that share one k (e.g. the three defense tiers of a situation)."""
    for thr in K_THRESHOLDS:            # prefer n >= 100 (the doc's rule); relax only if that leaves too few observations
        do, de, nn, neff, ddo, dde = [], [], [], [], [], []
        for nd in group:
            T = nodes[nd]; par = parent_of[nd]
            ok = bench_mask & (T["full"].n >= thr).values & (T[0].n >= thr / 5).values & (T[1].n >= thr / 5).values
            if par is None:
                p0 = p1 = rapm_ser; ne = T["full"].n
            else:
                P = nodes[par]; p0, p1 = raw_of(P[0], own), raw_of(P[1], own)
                ne = T["full"].n * P["full"].n / (P["full"].n - T["full"].n).clip(lower=1)
            do.append((raw_of(T[0], own) - p0)[ok]); de.append((raw_of(T[1], own) - p1)[ok]); nn.append(T["full"].n[ok]); neff.append(ne[ok])
            ddo.append((raw_of(T[0], own) - rapm_ser)[ok]); dde.append((raw_of(T[1], own) - rapm_ser)[ok])
        do, de, nn, neff, ddo, dde = (pd.concat(x) for x in (do, de, nn, neff, ddo, dde))
        if len(do) >= K_MIN_OBS:
            break
    side = do.index.get_level_values("side")
    rh = float(np.corrcoef(do, de)[0, 1]) if len(do) > 30 else np.nan
    r = 2 * rh / (1 + rh) if rh == rh else np.nan
    rr = max(r, R_FLOOR) if r == r else R_FLOOR
    nbar = float(neff.median()) if len(neff) else np.nan
    k = nbar * (1 - rr) / rr if nbar == nbar else 250.0
    rh_doc = float(np.corrcoef(ddo, dde)[0, 1]) if len(do) > 30 else np.nan
    r_doc = 2 * rh_doc / (1 + rh_doc) if rh_doc == rh_doc else np.nan
    row = {"situation": label, "min_poss": thr, "n_player_season_sides": int(len(do)), "r_half": rh, "se_r_half": (1 - rh ** 2) / np.sqrt(max(len(do) - 1, 1)) if rh == rh else np.nan, "r": r, "n_median": float(nn.median()) if len(nn) else np.nan,
           "n_median_effective": nbar, "k": k, "no_signal": int(not (r > R_FLOOR)),
           "r_half_off": float(np.corrcoef(do[side == 0], de[side == 0])[0, 1]) if (side == 0).sum() > 30 else np.nan,
           "r_half_def": float(np.corrcoef(do[side == 1], de[side == 1])[0, 1]) if (side == 1).sum() > 30 else np.nan,
           "r_half_vs_overall_rapm": rh_doc, "r_vs_overall_rapm": r_doc}
    return k, row


def prior_season_pool(base, n, e):
    """For each row: decay-weighted n and n*e summed over the same player's rows (any team) one and two seasons back."""
    df = pd.DataFrame({"n": n.values, "ne": (n * e.fillna(0)).values}, index=base).reset_index()
    df["y"] = df.season.str[:4].astype(int)
    g = df.groupby(["player", "y", "side"])[["n", "ne"]].sum()
    add_n = np.zeros(len(df)); add_ne = np.zeros(len(df))
    for age in (1, 2):
        idx = pd.MultiIndex.from_arrays([df.player, df.y - age, df.side])
        x = g.reindex(idx).fillna(0).values
        add_n += POOL_DECAY[age] * x[:, 0]; add_ne += POOL_DECAY[age] * x[:, 1]
    return pd.Series(add_n, index=base), pd.Series(add_ne, index=base)


def shrink_tree(nodes, order, parent_of, ktype, ks, own, rapm_ser, sigma_fallback, root_scores=None):
    """Run the hierarchy. `order` lists nodes parents-first. Root node (parent None) shrinks toward RAPM, unless
    `root_scores` gives ready-made (score1, score_final) for a virtual root called 'ALL' that the top nodes hang from.
    Returns {node: DataFrame} with n, raw, score (final), w, se, ladder, score1 (single season), w1, n_used, lev."""
    res = {}; base = rapm_ser.index
    raw_all = raw_of(nodes[order[0]]["full"], own) if root_scores is None else root_scores["raw_all"]
    th1 = {}; thf = {}
    for nd in order:
        T = nodes[nd]["full"]; k = ks[ktype[nd]]; par = parent_of[nd]
        n = T.n; raw = raw_of(T, own)
        var = (T.s2 / n.where(n > 0) - (T.s1 / n.where(n > 0)) ** 2)
        sigma = np.sqrt(var.where(n >= 30)).fillna(sigma_fallback)
        w1 = n / (n + k)
        if par is None and root_scores is None:          # the All node: deviation is from overall RAPM
            dev_obs = (raw - rapm_ser); p1 = pd.Series(0.0, index=base); pf = p1
        else:
            dev_obs = raw - raw_all
            p1 = th1[par] if par is not None else pd.Series(0.0, index=base)
            pf = thf[par] if par is not None else pd.Series(0.0, index=base)
        e1 = (dev_obs - p1)                                # innovation vs single-season parent
        t1 = p1 + w1 * e1.fillna(0)
        add_n, add_ne = prior_season_pool(base, n, e1)
        n_pool = n + add_n; e_pool = ((n * e1.fillna(0) + add_ne) / n_pool.where(n_pool > 0)).fillna(0)
        w_pool = n_pool / (n_pool + k)
        use_pool = (w1 < 0.5) & (add_n > 0)
        tf_season = pf + w1 * (dev_obs - pf).fillna(0)
        tf_pool = pf + w_pool * e_pool
        tf = tf_season.where(~use_pool, tf_pool)
        w = w1.where(~use_pool, w_pool); n_used = n.where(~use_pool, n_pool)
        if par is None and root_scores is None:          # children measure their offsets from the All level, so the root's own offset is 0 for them
            th1[nd] = pd.Series(0.0, index=base); thf[nd] = pd.Series(0.0, index=base)
        else:
            th1[nd] = t1; thf[nd] = tf
        res[nd] = pd.DataFrame({"n": n, "raw": raw, "theta1": t1, "theta": tf, "w1": w1, "w": w, "n_used": n_used,
                                "se": 100 * sigma / np.sqrt(n_used + k), "ladder": np.where(use_pool, "pooled3", "season"), "lev": T.lev})
    return res


def flag_of(w, n_used_side):
    return np.select([(w < 0.25) | (n_used_side < 50), w < 0.5], ["thin", "limited"], "ok")


# ------------------------------------------------------------------------------------------------ main
def main():
    rapm = load("rapm.pkl")
    sl = {s: load(f"slices_{s}.pkl") for s in SEASONS}
    boots = {s: load(f"boot_{s}.pkl") for s in SEASONS if os.path.exists(os.path.join(TMP, f"boot_{s}.pkl"))}
    L, repl = lbv_table(sl, rapm, boots)
    repl.round(4).to_csv(os.path.join(OUT, "replacement.csv"), index=False)
    keep = L[L.minutes >= MIN_MINUTES_OUTPUT].copy()
    cols = ["player", "team", "season", "gp", "gs", "bench_games", "bench_pct", "mpg", "minutes", "bench_eligible", "judged_on", "poss_off", "poss_def",
            "lev_off", "lev_def", "o", "d", "net", "sd_o", "sd_d", "sd_net", "repl_o", "repl_d", "lbv", "lbv_lo", "lbv_hi", "lbv100", "sd_lbv100", "interval_level"]
    if "lbv_lo_boot" in keep:
        cols += ["lbv_lo_boot", "lbv_hi_boot"]
    rnd = {c: 2 for c in ["mpg", "o", "d", "net", "sd_o", "sd_d", "sd_net", "repl_o", "repl_d", "lbv100", "sd_lbv100"]}
    rnd.update({c: 1 for c in ["lev_off", "lev_def", "lbv", "lbv_lo", "lbv_hi", "lbv_lo_boot", "lbv_hi_boot", "minutes"]}); rnd["bench_pct"] = 3
    keep[cols].round(rnd).astype({"poss_off": int, "poss_def": int, "gs": int, "bench_games": int}).sort_values(["season", "lbv"], ascending=[True, False]) \
        .to_csv(os.path.join(OUT, "lbv_players.csv"), index=False)

    # ---------------- base index for situational tables: (player, team, season, side), players with >= 100 minutes
    kb = keep[["player", "team", "season", "judged_on", "bench_eligible", "o", "d", "repl_o", "repl_d"]]
    b2 = pd.concat([kb.assign(side=0), kb.assign(side=1)], ignore_index=True)
    base = pd.MultiIndex.from_frame(b2[PK])
    meta = b2.set_index(PK)
    rapm_ser = pd.Series(np.where(b2.side == 0, b2.o, b2.d), index=base)
    ownd = pd.concat([sl[s]["own"] for s in SEASONS]).set_index(["player", "season"])
    oi = pd.MultiIndex.from_arrays([b2.player, b2.season])
    own = pd.Series(np.where(b2.side == 0, ownd.o_used.reindex(oi).values, ownd.d_used.reindex(oi).values), index=base)
    bench_mask = (b2.bench_eligible == 1).values
    judged = kb[["player", "team", "season", "judged_on"]]
    sigma_fb = float(np.mean([sl[s]["checks"]["sd_base"] for s in SEASONS]))

    # ---------------- situations x defense tiers
    sit = pd.concat([sl[s]["sit"] for s in SEASONS], ignore_index=True)
    sit["tier"] = sit.tier.map(dict(enumerate(TIERS)))
    nt = node_sums(sit, base, judged, ["sit", "tier"])
    zero = {key: pd.DataFrame(0.0, index=base, columns=["n", "s1", "s2", "lev"]) for key in ("full", 0, 1)}
    nodes = {}
    for sname in SITS:
        for t in TIERS:
            nodes[(sname, t)] = nt.get((sname, t), zero)
        nodes[(sname, "all")] = add_nodes(add_nodes(nodes[(sname, "top")], nodes[(sname, "mid")]), nodes[(sname, "bottom")])
    parent_of = {("all", "all"): None}
    for sname in ["home", "away", "b2b", "trail10_q13", "lead10_q13", "high_lev"]:
        parent_of[(sname, "all")] = ("all", "all")
    parent_of[("clutch", "all")] = ("high_lev", "all")
    parent_of[("clutch_trail", "all")] = ("clutch", "all"); parent_of[("clutch_lead_tied", "all")] = ("clutch", "all")
    order = list(parent_of)
    for sname in SITS:
        for t in TIERS:
            parent_of[(sname, t)] = (sname, "all"); order.append((sname, t))
    ktype = {nd: (nd[0] if nd[1] == "all" else nd[0] + " x defense tier") for nd in order}
    ks, krows = {}, []
    for kt in dict.fromkeys(ktype.values()):
        ks[kt], row = estimate_k(nodes, [nd for nd in order if ktype[nd] == kt], parent_of, own, rapm_ser, bench_mask, kt)
        row["parent"] = "overall RAPM" if kt == "all" else ("same situation, all defenses" if "x defense" in kt else parent_of[(kt, "all")][0])
        krows.append(row)
    res = shrink_tree(nodes, order, parent_of, ktype, ks, own, rapm_ser, sigma_fb)

    def assemble(res, nd_list, label_fn):
        """Long table: one row per player-team-season x node with both sides side by side."""
        rows = []
        score_all = {"1": rapm_ser + res_all["theta1"], "f": rapm_ser + res_all["theta"]}
        for nd in nd_list:
            r = res[nd].copy()
            is_root = (nd == ("all", "all"))
            r["score"] = score_all["f"] if is_root else score_all["f"] + r.theta
            r["score1"] = score_all["1"] if is_root else score_all["1"] + r.theta1
            o_, d_ = r.xs(0, level="side"), r.xs(1, level="side")
            m = meta.xs(0, level="side")
            t = pd.DataFrame({"n_off": o_.n, "n_def": d_.n, "raw_off": o_.raw, "raw_def": d_.raw, "score_off": o_.score, "score_def": d_.score,
                              "score_net": o_.score + d_.score, "w_off": o_.w, "w_def": d_.w, "se_net": np.sqrt(o_.se ** 2 + d_.se ** 2),
                              "lev_sum": o_.lev + d_.lev, "ladder": np.where((o_.ladder == "pooled3") | (d_.ladder == "pooled3"), "pooled3", "season"),
                              "n_used": (o_.n_used + d_.n_used) / 2, "score_net_season": o_.score1 + d_.score1, "w_season": (o_.w1 + d_.w1) / 2})
            t["w"] = (t.w_off + t.w_def) / 2
            t["situational_lbv100"] = t.score_net - (m.repl_o + m.repl_d)
            t["situational_lbv_total"] = ((o_.score - m.repl_o) * o_.lev + (d_.score - m.repl_d) * d_.lev) / 100
            t["flag"] = flag_of(t.w, t.n_used)
            for kcol, v in label_fn(nd).items():
                t[kcol] = v
            rows.append(t.reset_index())
        return pd.concat(rows, ignore_index=True)

    res_all = res[("all", "all")]
    S = assemble(res, order, lambda nd: {"situation": nd[0], "tier": nd[1]})
    S = S[(S.n_off + S.n_def) > 0]
    scol = ["player", "team", "season", "situation", "tier", "n_off", "n_def", "raw_off", "raw_def", "score_off", "score_def", "score_net", "w_off", "w_def", "w",
            "se_net", "lev_sum", "situational_lbv100", "situational_lbv_total", "flag", "ladder", "n_used", "score_net_season", "w_season"]
    r2 = {c: 2 for c in ["raw_off", "raw_def", "score_off", "score_def", "score_net", "se_net", "situational_lbv100", "score_net_season"]}
    r2.update({c: 3 for c in ["w_off", "w_def", "w", "w_season"]}); r2.update({"lev_sum": 1, "n_used": 0, "situational_lbv_total": 1})
    S[scol].round(r2).astype({"n_off": int, "n_def": int, "n_used": int}).to_csv(os.path.join(OUT, "situ.csv"), index=False)

    # ---------------- coach-tab cells: score bucket (all times) -> cell; both hang from the All score
    cell = pd.concat([sl[s]["cell"] for s in SEASONS], ignore_index=True)
    ct = node_sums(cell, base, judged, ["tb", "sb"])
    cn, cpar, corder, cktype = {}, {}, [], {}
    for sb in range(7):
        parts = [ct.get((tb, sb), zero) for tb in range(3)]
        cn[("allt", sb)] = add_nodes(add_nodes(parts[0], parts[1]), parts[2]); cpar[("allt", sb)] = None; corder.append(("allt", sb)); cktype[("allt", sb)] = "coach: score bucket (all times)"
    for sb in range(7):
        for tb in range(3):
            cn[(tb, sb)] = ct.get((tb, sb), zero); cpar[(tb, sb)] = ("allt", sb); corder.append((tb, sb)); cktype[(tb, sb)] = "coach: time x score cell"
    # k: score buckets deviate from the player's All level; cells from their score bucket
    cn_k = dict(cn); cn_k["ALL"] = nodes[("all", "all")]
    cpar_k = {nd: (cpar[nd] if cpar[nd] is not None else "ALL") for nd in corder}
    for kt in dict.fromkeys(cktype.values()):
        ks[kt], row = estimate_k(cn_k, [nd for nd in corder if cktype[nd] == kt], cpar_k, own, rapm_ser, bench_mask, kt)
        row["parent"] = "All situations" if "bucket" in kt else "same score bucket, all times"; krows.append(row)
    cres = shrink_tree(cn, corder, cpar, cktype, ks, own, rapm_ser, sigma_fb, root_scores={"raw_all": raw_of(nodes[("all", "all")]["full"], own)})
    Cc = assemble(cres, [nd for nd in corder if nd[0] != "allt"], lambda nd: {"time_bucket": TIME_B[nd[0]], "score_bucket": SCORE_B[nd[1]]})
    Cs = assemble(cres, [nd for nd in corder if nd[0] == "allt"], lambda nd: {"time_bucket": "All times", "score_bucket": SCORE_B[nd[1]]})
    Cc = pd.concat([Cc, Cs], ignore_index=True); Cc = Cc[(Cc.n_off + Cc.n_def) > 0]; Cc["n"] = Cc.n_off + Cc.n_def
    ccol = ["player", "team", "season", "time_bucket", "score_bucket", "n", "n_off", "n_def", "score_off", "score_def", "score_net", "w", "se_net", "flag", "ladder"]
    Cc[ccol].round({"score_off": 2, "score_def": 2, "score_net": 2, "w": 3, "se_net": 2}).astype({"n": int, "n_off": int, "n_def": int}).to_csv(os.path.join(OUT, "coach_cells.csv"), index=False)

    K = pd.DataFrame(krows)

    # ---------------- validation
    A = S[(S.situation == "all") & (S.tier == "all")].merge(keep[["player", "team", "season", "o", "d", "net", "bench_eligible", "lbv100", "minutes", "poss_off"]], on=["player", "team", "season"])
    wts = A.n_off + A.n_def
    VAL["all_raw_vs_rapm"] = {"corr_raw_net_vs_rapm_net_all_players": float(A[["raw_off", "raw_def"]].sum(axis=1).corr(A.net)),
                              "corr_raw_net_vs_rapm_net_bench_eligible": float(A[A.bench_eligible == 1][["raw_off", "raw_def"]].sum(axis=1).corr(A[A.bench_eligible == 1].net)),
                              "corr_all_score_vs_rapm_net": float(A.score_net.corr(A.net)), "mean_abs_diff_all_score_vs_rapm": float((A.score_net - A.net).abs().mean()),
                              "poss_weighted_mean_raw_off_minus_rapm_o": float(((A.raw_off - A.o) * A.n_off).sum() / A.n_off.sum()),
                              "poss_weighted_mean_raw_def_minus_rapm_d": float(((A.raw_def - A.d) * A.n_def).sum() / A.n_def.sum())}
    VAL["residual_centering"] = {s: sl[s]["checks"] for s in SEASONS}
    # season-to-season stability (same player, consecutive seasons; his highest-minute team row each season)
    def stab(df, col, mask=None):
        d = df if mask is None else df[mask]
        d = d.sort_values("wt", ascending=False).drop_duplicates(["player", "season"]).assign(y=lambda x: x.season.str[:4].astype(int))
        j = d.merge(d.assign(y=d.y - 1), on=["player", "y"], suffixes=("", "_next"))
        return (float(j[col].corr(j[col + "_next"])), int(len(j))) if len(j) > 20 else (np.nan, int(len(j)))
    kb2 = keep.assign(wt=keep.minutes)
    VAL["stability_lbv100"] = dict(zip(["r_all_players_100min", "n_pairs"], stab(kb2, "lbv100")))
    VAL["stability_lbv100_bench_eligible"] = dict(zip(["r", "n_pairs"], stab(kb2, "lbv100", kb2.bench_eligible == 1)))
    VAL["stability_lbv_total_bench_eligible"] = dict(zip(["r", "n_pairs"], stab(kb2, "lbv", kb2.bench_eligible == 1)))
    S2 = S.merge(keep[["player", "team", "season", "net", "bench_eligible"]], on=["player", "team", "season"]).assign(wt=lambda x: x.n_off + x.n_def)
    S2["offset_season"] = S2.score_net_season - S2.net; S2["raw_net"] = S2.raw_off + S2.raw_def
    st_rows = []
    for (sname, tier), g in S2.groupby(["situation", "tier"]):
        m = (g.bench_eligible == 1) & (g.n_off >= 50) & (g.n_def >= 50) if sname.startswith("clutch") else (g.bench_eligible == 1) & (g.n_off >= 100) & (g.n_def >= 100)
        r1, n1 = stab(g, "score_net_season", m); r2_, _ = stab(g, "offset_season", m); r3, _ = stab(g, "score_net", m)
        st_rows.append({"situation": sname, "tier": tier, "pairs": n1, "r_score_single_season": r1, "r_offset_from_rapm_single_season": r2_, "r_final_score": r3})
    stt = pd.DataFrame(st_rows)
    stt.round(3).to_csv(os.path.join(OUT, "situ_stability.csv"), index=False)
    K = K.merge(stt[stt.tier == "all"][["situation", "r_score_single_season", "r_offset_from_rapm_single_season"]].rename(
        columns={"r_score_single_season": "yoy_r_score", "r_offset_from_rapm_single_season": "yoy_r_offset"}), on="situation", how="left")
    med = S2[(S2.bench_eligible == 1)].groupby(["situation", "tier"]).agg(median_n_per_side=("wt", lambda x: float(np.median(x) / 2)), share_ok=("flag", lambda x: float((x == "ok").mean())),
                                                                       share_thin=("flag", lambda x: float((x == "thin").mean())), share_pooled=("ladder", lambda x: float((x == "pooled3").mean())),
                                                                       median_w=("w", "median")).reset_index()
    med.round(3).to_csv(os.path.join(OUT, "situ_sample_sizes.csv"), index=False)
    K.round(4).to_csv(os.path.join(OUT, "situ_k.csv"), index=False)
    VAL["lbv_interval"] = {"level": INTERVAL_LEVEL, "method": "posterior sd", "median_sd_lbv100_bench_eligible": float(keep[keep.bench_eligible == 1].sd_lbv100.median())}
    if "sd_lbv_boot" in keep:
        be = keep[keep.bench_eligible == 1]
        VAL["lbv_interval"]["median_ratio_bootstrap_sd_to_posterior_sd_bench"] = float((be.sd_lbv_boot / be.sd_lbv).median())
    VAL["counts"] = {"lbv_players_rows": int(len(keep)), "bench_eligible_rows": int(keep.bench_eligible.sum()), "situ_rows": int(len(S)), "coach_rows": int(len(Cc))}
    VAL["possession_checks"] = {s: load(f"poss_{s}.pkl")["checks"] for s in SEASONS}
    VAL["team_def_2025_26"] = sl["2025-26"]["teamdef"].sort_values("rank")[["team", "drtg", "rank", "tier"]].round(1).to_dict("records")
    json.dump(VAL, open(os.path.join(OUT, "validation.json"), "w"), indent=1, default=float)
    pd.concat([sl[s]["teamdef"] for s in SEASONS])[["season", "team", "drtg", "rank", "tier"]].round(2).to_csv(os.path.join(OUT, "team_def_tiers.csv"), index=False)
    pd.set_option("display.width", 250)
    print(K.round(3).to_string()); print(repl.round(2).to_string()); print(med.round(2).to_string())
    print(json.dumps({k: VAL[k] for k in ["all_raw_vs_rapm", "stability_lbv100", "stability_lbv100_bench_eligible", "stability_lbv_total_bench_eligible", "lbv_interval", "counts"]}, indent=1))
    for s in ("2023-24", "2025-26"):
        print(keep[(keep.season == s) & (keep.bench_eligible == 1)].sort_values("lbv", ascending=False).head(10)[["player", "team", "gp", "mpg", "o", "d", "lbv", "lbv_lo", "lbv_hi", "lbv100", "sd_lbv100"]].round(2).to_string())


if __name__ == "__main__":
    main()
