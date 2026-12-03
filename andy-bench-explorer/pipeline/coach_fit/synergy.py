"""Pair synergy for the Coach tab: how a pair's lineups did beyond what all ten players' LBV ratings predicted.
residual per lineup stretch = actual margin - expected margin from the ten ratings (+ home edge); summed per teammate
pair; shrunk toward 0 by k possessions estimated from an odd/even-game split-half test (pair chemistry barely repeats)."""
import pandas as pd, numpy as np, pickle, json, itertools
W = "/home/claude/work"
L = pd.read_csv(f"{W}/lbv/out/lbv_players.csv"); R = pd.read_csv(f"{W}/lbv/out/replacement.csv").set_index("season")
SEAS = sorted(L.season.unique())
rows = []
for S in SEAS:
    net = L.drop_duplicates(["player", "season"]).query("season == @S").set_index("player").net
    d = pickle.load(open(f"{W}/seasons/{S[:4]}.pkl", "rb")); seg = d["seg"]; seg = seg[seg.game_id.str.startswith("002")]
    H = seg[[f"h{i}" for i in range(1, 6)]].values; A = seg[[f"a{i}" for i in range(1, 6)]].values
    nh = np.vectorize(lambda p: net.get(p, 0.0))(H).sum(1); na = np.vectorize(lambda p: net.get(p, 0.0))(A).sum(1)
    poss = (seg.ph.values + seg.pa.values) / 2; home = R.at[S, "home_per100"]
    resid_h = (seg.dh.values - seg.da.values) - (nh - na + home) * poss / 100
    odd = (seg.game_id.str[-1].astype(int) % 2).values
    parts = []
    for side, F, sign, tcol in (("h", H, 1, "ht"), ("a", A, -1, "at")):
        res = sign * resid_h; team = seg[tcol].values
        for i, j in itertools.combinations(range(5), 2):
            a, b = F[:, i], F[:, j]; lo = np.where(a < b, a, b); hi = np.where(a < b, b, a)
            parts.append(pd.DataFrame({"team": team, "p1": lo, "p2": hi, "poss": poss, "res": res, "odd": odd}))
    g = pd.concat(parts).groupby(["team", "p1", "p2", "odd"], sort=False).agg(poss=("poss", "sum"), res=("res", "sum")).reset_index(); g["season"] = S
    rows.append(g); del parts
    print(S, len(g), flush=True)
G = pd.concat(rows)
# split-half reliability on pairs with 300+ possessions in each half
h = G.pivot_table(index=["season", "team", "p1", "p2"], columns="odd", values=["poss", "res"]).dropna()
h = h[(h[("poss", 0)] >= 300) & (h[("poss", 1)] >= 300)]
r0 = h[("res", 0)] / h[("poss", 0)] * 100; r1 = h[("res", 1)] / h[("poss", 1)] * 100
rh = float(np.corrcoef(r0, r1)[0, 1]); r = max(2 * rh / (1 + rh), 0.02)
nbar = float((h[("poss", 0)] + h[("poss", 1)]).median()); k = nbar * (1 - r) / r
print(f"pairs tested {len(h)}, split-half r_half={rh:.3f}, r={r:.3f}, median poss {nbar:.0f}, k={k:.0f}")
T = G.groupby(["season", "team", "p1", "p2"]).agg(poss=("poss", "sum"), res=("res", "sum")).reset_index()
T = T[T.poss >= 100]
T["raw100"] = T.res / T.poss * 100; T["syn100"] = T.res / (T.poss + k) * 100
T.to_pickle(f"{W}/po2/synergy.pkl")
json.dump({"r_half": rh, "r": r, "k": k, "n_pairs_tested": len(h), "median_poss": nbar}, open(f"{W}/po2/synergy_k.json", "w"))
print(T.syn100.describe().round(2).to_dict())
print(T.sort_values("syn100").tail(5)[["season", "team", "p1", "p2", "poss", "raw100", "syn100"]].to_string())
