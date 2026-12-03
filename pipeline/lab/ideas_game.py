"""Game-story ideas 29-30."""
import os
import sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labcommon import *
R = pd.read_pickle(f"{CACHE}/bench_runs.pkl")
R = R[R.m0.abs() <= 5]
top = pd.concat([R.sort_values("marg", ascending=False).groupby("season").head(10), R.sort_values("marg").groupby("season").head(5)])
out, stories = [], []
for s, grp in top.groupby("season"):
    d = load(s); seg, starters, games = d["seg"], d["starters"], d["games"]
    for r in grp.itertuples():
        S = seg[(seg.game_id == r.game_id) & (seg.dur > 0)]
        side = "h" if games.loc[r.game_id, "ht"] == r.team else "a"; cols = H if side == "h" else A
        W_ = S[(S.g0 >= r.g0) & (S.g0 < r.g0 + r.dur)]
        on = pd.concat([pd.DataFrame({"p": W_[c], "d": W_.dur}) for c in cols]).groupby("p").d.sum()
        bench = [p for p in on.sort_values(ascending=False).index if p not in starters[(r.game_id, side)]][:4]
        g = games.loc[r.game_id]
        q_clock = (r.g0 - (r.period - 1) * 720) if r.period <= 4 else (r.g0 - 2880 - (r.period - 5) * 300)
        qlen = 720 if r.period <= 4 else 300
        rem = qlen - q_clock
        fin = (g.hs - g.as_) * (1 if side == "h" else -1)
        out.append({"season": s, "date": g.date, "team": r.team, "opp": r.opp, "period": int(r.period), "start_clock": f"{int(rem//60)}:{int(rem%60):02d}",
                    "start_margin": int(r.m0), "run_margin": int(r.marg), "minutes": round(r.dur / 60, 1), "bench_players": bench, "final_margin": int(fin), "game_id": r.game_id})
T = pd.DataFrame(out)
write_idea(29, "biggest_bench_runs", title="Biggest bench-unit runs each season",
           perspective="game", audience_question="When did a second unit swing a close game the most?",
           one_sentence="The largest scoring runs by lineups with 3+ bench players that started with the game within 5 points, each season (top 10 runs and worst 5 collapses).",
           label="descriptive", why_label="Exact play-by-play events; story material, not a player rating.",
           chart={"type": "table", "x": "run_margin (lollipop column)", "y": "date - team vs opp", "color": "positive vs negative run",
                  "notes": "Columns: date, team vs opp, quarter & clock, score at start, run, minutes, bench players, final margin. Link a row to idea 30's game line where available.",
                  "recommended_default_selection": {"season": SEASONS[-1]}},
           data=rows(T[["season", "date", "team", "opp", "period", "start_clock", "start_margin", "run_margin", "minutes", "bench_players", "final_margin", "game_id"]], nd=1),
           caveats="A run = continuous time with 3+ players on the floor who did not start that game; runs of 60+ seconds. Start clock = time left in the quarter.")
# ---------- 30 game line: pick per season the biggest positive run in a game the bench team won by 6 or less
GM = pd.concat([load(s)["games"].assign(season=s) for s in SEASONS])
R2 = R.join(GM[["ht", "hs", "as_", "date"]], on="game_id")
R2["final_margin"] = np.where(R2.team == R2.ht, R2.hs - R2.as_, R2.as_ - R2.hs)
pick = R2[(R2.marg > 0) & (R2.final_margin > 0) & (R2.final_margin <= 6)].sort_values("marg", ascending=False).groupby("season").head(1)
gl = []
for r in pick.itertuples():
    d = load(r.season); seg, starters = d["seg"], d["starters"]
    S = seg[(seg.game_id == r.game_id) & (seg.dur > 0)].copy()
    team_h = d["games"].loc[r.game_id, "ht"] == r.team
    nbh = 5 - sum(np.array([p in starters[(r.game_id, "h")] for p in S[c]]) for c in H)
    nba = 5 - sum(np.array([p in starters[(r.game_id, "a")] for p in S[c]]) for c in A)
    wp = S.wp0 if team_h else 1 - S.wp0; mg = S.m0 if team_h else -S.m0
    nb_t = nbh if team_h else nba; nb_o = nba if team_h else nbh
    pts = pd.DataFrame({"t": (S.g0 / 60).round(2), "wp": wp.round(3), "margin": mg, "nb": nb_t, "nb_opp": nb_o})
    pts = pts[pts.t.diff().fillna(1) != 0]
    on = pd.concat([pd.DataFrame({"p": S[c], "d": S.dur}) for c in (H if team_h else A)])
    Wn = S[(S.g0 >= r.g0) & (S.g0 < r.g0 + r.dur)]
    on = pd.concat([pd.DataFrame({"p": Wn[c], "d": Wn.dur}) for c in (H if team_h else A)]).groupby("p").d.sum().sort_values(ascending=False)
    bench = [p for p in on.index if p not in starters[(r.game_id, "h" if team_h else "a")]][:4]
    q = r.g0 - (r.period - 1) * 720 if r.period <= 4 else r.g0 - 2880 - (r.period - 5) * 300; rem = (720 if r.period <= 4 else 300) - q
    gl.append({"season": r.season, "date": r.date, "team": r.team, "opp": r.opp, "final_margin": int(r.final_margin),
               "run": f"{int(r.marg):+d} in {r.dur/60:.1f} min, Q{int(r.period)} from {int(rem//60)}:{int(rem%60):02d}",
               "bench_players": bench, "points": rows(pts, nd=3)})
write_idea(30, "game_story_line", title="Game story: where the bench swung it",
           perspective="game", audience_question="In a close win, when did our bench change the game?",
           one_sentence="Win probability through the game for the team, with stretches where 3+ of its bench players were on the floor shaded; one featured close game per season.",
           label="descriptive", why_label="Exact game flow from the play-by-play; win probability from the project's fitted margin-and-time model.",
           chart={"type": "line", "x": "game minute (t)", "y": "team win probability (wp)", "color": "shade where nb >= 3 (team bench unit); optional lighter shading for opponent nb_opp >= 3",
                  "notes": "One game per season (selector by season). Title from 'run' and 'bench_players'.", "recommended_default_selection": {"season": SEASONS[-1]}},
           data=gl, caveats="Featured game = biggest bench-unit run in a game the team won by 6 or fewer. Win probability is a simple model of margin and time left (no team strength).")
