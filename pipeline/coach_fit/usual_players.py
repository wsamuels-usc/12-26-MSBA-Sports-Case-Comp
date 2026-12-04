"""Coach tab: who is usually on the floor at each moment, built player by player.
For each season, team, quarter, time left (12:00, 9:00, 6:00, 3:00, 1:00; OT 3:00, 1:00) and score bucket
(behind 9+, within 8, ahead 9+): in how many of the team's games was each player on the floor at that instant.
The five = most-used players, keeping at least 1 guard and 1 big and at most 3 bigs.
Replaces the old 'most common exact five-man lineup', which often rested on 1-4 games.
Stored in coach_lbv.json teams[si][team]['at'][q|t] = 'ids.N.shares' per bucket (N = games, shares = % on floor)."""
import json, pickle, sys, collections, numpy as np
import os; W = os.environ.get("BENCH_WORK", "."); F = sys.argv[1] if len(sys.argv) > 1 else f"{W}/dashboard/coach_lbv.json"
C = json.load(open(F)); GRID = [720, 540, 360, 180, 60]; MIN_N = 8

def pick5(names, pos, share, mpg):
    order = sorted(range(len(names)), key=lambda i: (-share[i], -mpg[i]))
    five = []
    for i in order:
        if share[i] <= 0 or len(five) == 5: continue
        cand = five + [i]; g = sum('G' in pos[j] for j in cand); b = sum('B' in pos[j] for j in cand)
        left = 5 - len(cand); need = (g < 1) + (b < 1)
        if b > 3 or need > left: continue
        five = cand
    return five if len(five) == 5 else None

for si, S in enumerate(C["seasons"]):
    P = pickle.load(open(f"{W}/seasons/{int(S[:4])}.pkl", "rb")); seg = P["seg"]; seg = seg[seg.game_id.str.startswith("002")]
    g0, end = seg.g0.values, (seg.g0 + seg.dur).values
    T = C["teams"][si]
    for tm in T: T[tm]["at"] = {}
    for q in range(1, 6):
        for t in GRID:
            if q == 5 and t > 300: continue
            E = (q - 1) * 720 + (720 - t) if q <= 4 else 2880 + (300 - t)
            hit = seg[(g0 <= E) & (end > E) & (seg.period == q)].drop_duplicates("game_id")
            games = collections.Counter(); on = collections.defaultdict(collections.Counter)
            for side, tcol, sg in [("h", "ht", 1), ("a", "at", -1)]:
                fives = hit[[f"{side}{i}" for i in range(1, 6)]].values
                for tm, f5, m in zip(hit[tcol].values, fives, hit.m0.values * sg):
                    b = 0 if m <= -9 else 2 if m >= 9 else 1
                    games[(tm, b)] += 1
                    for p in f5: on[(tm, b)][p] += 1
            for tm, d in T.items():
                names = [a[0] for a in d["players"]]; pos = [(a[9] if len(a) > 9 and a[9] else "W") for a in d["players"]]; mpg = [a[4] or 0 for a in d["players"]]
                parts = ["", "", ""]
                for b in range(3):
                    n = games[(tm, b)]
                    if n < MIN_N: continue
                    share = [on[(tm, b)][p] / n for p in names]
                    five = pick5(names, pos, share, mpg)
                    if not five or len(names) > 36: continue
                    parts[b] = "".join(np.base_repr(i, 36).lower() for i in five) + "." + str(n) + "." + ",".join(str(round(100 * share[i])) for i in five)
                if any(parts): d["at"][f"{q}|{t}"] = ";".join(parts)
    print(S, flush=True)
json.dump(C, open(F, "w"), separators=(",", ":"), ensure_ascii=False)
t = C["teams"][C["seasons"].index("2023-24")]
for tm in ["GSW", "MIN"]:
    nm = [a[0] for a in t[tm]["players"]]
    for k in ["4|180", "2|720"]:
        for x in t[tm]["at"][k].split(";"):
            if x: ids, n, s = x.split("."); print(tm, k, n, [nm[int(c, 36)] for c in ids], s)
