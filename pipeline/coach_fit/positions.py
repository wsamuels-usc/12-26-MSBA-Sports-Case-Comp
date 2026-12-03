"""Position labels from play-by-play only (no outside position data): Guard = ball handler, Wing, Big; a player can
have more than one. Percentiles within season among players with 500+ minutes (all games)."""
import pandas as pd, numpy as np, json
W = "/home/claude/work"
L = pd.read_csv(f"{W}/lbv/out/lbv_players.csv"); SEAS = sorted(L.season.unique())
MIN = L.groupby(["season", "player"]).minutes.sum()
def pctl(pool, v):
    pool = np.sort(pool[~np.isnan(pool)]); lt = np.searchsorted(pool, v, "left"); le = np.searchsorted(pool, v, "right")
    return np.where(np.isnan(v), np.nan, (lt + (le - lt) / 2) / len(pool) * 100)
out = []
for S in SEAS:
    r = pd.read_pickle(f"{W}/lab/cache/role_pg_{S}.pkl").groupby("player").sum(numeric_only=True)
    d = pd.read_pickle(f"{W}/po2/cache/all_{S}.pkl")
    m = MIN.xs(S); x = r.join(d, how="left").join(m.rename("min"), how="inner").fillna(0)
    x = x[x["min"] >= 100]; k = 36 / x["min"]
    f = pd.DataFrame({"ast": x.ast * k, "reb": (x.oreb + x.dreb) * k, "blk": x.blk * k,
                      "three": x.a3 / x.fga.clip(lower=1), "rim": x.arim / x.fga.clip(lower=1)}, index=x.index)
    big_pool = x["min"] >= 500
    P = pd.DataFrame({c: pctl(f.loc[big_pool, c].values, f[c].values) for c in f.columns}, index=f.index)
    size = (P.reb + P.blk) / 2   # rebounding + rim protection, regardless of where he shoots from (stretch bigs stay bigs)
    for p in f.index:
        a, z, t, bl = P.at[p, "ast"], size[p], P.at[p, "three"], P.at[p, "blk"]
        pos = []
        big = z >= 70 and (bl >= 60 or P.at[p, "rim"] >= 60 or z >= 85)
        if a >= 65 and (not big or a >= 90): pos.append("G")
        if big: pos.append("B")
        if not pos or (t >= 45 and not big and a < 88) or ("G" in pos and not big and z >= 60): pos.append("W")
        order = [q for q in ["G", "W", "B"] if q in pos]
        out.append([p, S, "/".join(order), round(a), round(z), round(t)])
O = pd.DataFrame(out, columns=["player", "season", "pos", "ast_pct", "big_score", "three_pct"])
O.to_csv(f"{W}/po2/positions.csv", index=False)
print(O.pos.value_counts().to_dict())
chk = ["Stephen Curry", "Nikola Jokic", "LeBron James", "Rudy Gobert", "Klay Thompson", "Draymond Green", "Naz Reid", "Alex Caruso", "Jalen Brunson", "Kevon Looney", "Mikal Bridges", "Josh Hart", "Brook Lopez", "Tyrese Haliburton", "Jayson Tatum", "Mike Conley", "Jaden McDaniels", "Jordan McLaughlin", "Monte Morris", "Karl-Anthony Towns", "Kyle Anderson", "Nickeil Alexander-Walker"]
print(O[(O.season == "2023-24") & O.player.isin(chk)][["player", "pos", "ast_pct", "big_score", "three_pct"]].to_string(index=False))
