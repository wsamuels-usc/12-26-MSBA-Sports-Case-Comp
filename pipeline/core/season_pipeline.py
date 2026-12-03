"""Per-season pipeline: regular-season events -> possessions, win probability, leverage, game-state segments.
Usage: python3 season_pipeline.py <season_csv> <out.pkl>
Works for both file formats (2014-15..2024-25 and 2025-26)."""
import pandas as pd, numpy as np, sys, pickle, time, os
CSV, OUT = sys.argv[1], sys.argv[2]; t0 = time.time()
y = int(os.path.basename(CSV)[:4]); season = f"{y}-{str(y+1)[2:]}"
A = ["a1","a2","a3","a4","a5"]; H = ["h1","h2","h3","h4","h5"]; L = A + H
hdr = pd.read_csv(CSV, nrows=0).columns
new = "team_possession" in hdr
use = ["game_id","data_set","date","period","away_score","home_score","elapsed","remaining_time","event_type","type","team","player","result","num","outof"] + L + (["home_team","away_team","team_possession"] if new else [])
df = pd.read_csv(CSV, dtype=str, usecols=use, keep_default_na=False).replace("", np.nan)
df["game_id"] = df.game_id.str.zfill(10)
df = df[df.game_id.str.startswith("002")]   # 002 = regular season incl. In-Season Tournament (004 playoffs, 005 play-in, 006 IST final)
df = df[df[L].notna().all(axis=1)].reset_index(drop=True)
for c in ["period","away_score","home_score","num","outof"]: df[c] = pd.to_numeric(df[c])
if new: df["player"] = df.player.str.split("/", n=1).str[-1]
sec = lambda s: s.str.split(":", expand=True).astype(float).pipe(lambda p: p[0]*3600 + p[1]*60 + p[2])
df["el"] = sec(df.elapsed); df["rem"] = sec(df.remaining_time)
df["dur"] = (df.groupby(["game_id","period"]).el.shift(-1) - df.el).fillna(0).clip(lower=0)
df["T"] = np.where(df.period <= 4, (4 - df.period)*720 + df.rem, df.rem)
df["gsec"] = np.where(df.period <= 4, (df.period - 1)*720 + df.el, 2880 + (df.period - 5)*300 + df.el)
df["m"] = df.home_score - df.away_score
if new:
    df["ht"] = df.home_team; df["at"] = df.away_team
else:
    ev = df[df.team.notna() & df.player.notna()]
    hf = np.array([p in r for p, r in zip(ev.player, ev[H].values.tolist())])
    ht = ev[hf].groupby("game_id").team.agg(lambda s: s.mode()[0]); at = ev[~hf].groupby("game_id").team.agg(lambda s: s.mode()[0])
    df["ht"] = df.game_id.map(ht); df["at"] = df.game_id.map(at)
g = df.groupby("game_id")
if new:
    tp = g.team_possession.ffill(); prev = tp.groupby(df.game_id).shift()
    newp = tp.notna() & ((tp != prev) | (df.period != g.period.shift()))
    df["ph"] = (newp & (tp == df["ht"])).astype(int); df["pa"] = (newp & (tp == df["at"])).astype(int)
else:
    side = np.where(df.team == df["ht"], 1, np.where(df.team == df["at"], -1, 0))
    made = (df.event_type == "shot") & (df.result == "made"); ft = df.event_type == "free throw"
    one = ft & (df.type == "free throw 1/1")
    and1 = set(zip(df.game_id[one], df.el[one], df.team[one]))
    is_and1 = np.array([(a, b, c) in and1 for a, b, c in zip(df.game_id, df.el, df.team)]) & made.values
    ft_end = ft & ~df.type.str.contains("technical|flagrant|clear path", na=False) & (df.num == df.outof) & (df.result == "made")
    miss = ((df.event_type == "shot") & (df.result == "missed")) | (ft & (df.result == "missed"))
    miss_team = df.team.where(miss).groupby(df.game_id).ffill()
    dreb = (df.type == "rebound defensive") | ((df.type == "team rebound") & (df.team != miss_team) & miss_team.notna())
    off = np.where((made & ~is_and1) | ft_end | (df.event_type == "turnover"), side, 0)
    off = np.where(dreb, -side, off)
    df["ph"] = (off == 1).astype(int); df["pa"] = (off == -1).astype(int)
mins = g.period.max().map(lambda p: 48 + 5*max(0, p - 4))
pace = float(((g.ph.sum() + g.pa.sum())/2/mins*48).mean())
last = g.tail(1).set_index("game_id"); df["home_win"] = df.game_id.map((last.home_score > last.away_score).astype(float))
def X_of(m, T): s = np.sqrt(T/60 + 1); return np.column_stack([np.ones_like(m), m, m/s])
X = X_of(df.m.values.astype(float), df["T"].values); yv = df.home_win.values; w = np.zeros(3)
for _ in range(30):
    p = 1/(1+np.exp(-X@w)); st = np.linalg.solve((X*(p*(1-p))[:, None]).T@X + 1e-6*np.eye(3), X.T@(yv-p)); w += st
    if np.abs(st).max() < 1e-9: break
wp = lambda m, T: 1/(1+np.exp(-X_of(m, T)@w))
m_, T_ = df.m.values.astype(float), df["T"].values
df["wp"] = wp(m_, T_); il = ~df.game_id.duplicated(keep="last"); df.loc[il, "wp"] = df.loc[il, "home_win"]
df["wpa_h"] = df.wp - df.groupby("game_id").wp.shift().fillna(wp(np.array([0.]), np.array([2880.]))[0])
d1 = (wp(m_+1, T_) - wp(m_-1, T_))/2; df["LI"] = d1/np.average(d1, weights=df.dur)
am = df.m.abs()
clutch = (df.period >= 4) & (df.rem <= 300) & (am <= 5); blow = (am >= 20) | ((df.period >= 3) & (am >= 16))
df["state"] = np.select([clutch, blow, am <= 5], [0, 3, 1], 2); df["sgn"] = np.sign(df.m).astype(int)
gg = df.groupby("game_id")
df["dh"] = (df.home_score - gg.home_score.shift().fillna(0)).clip(lower=0); df["da"] = (df.away_score - gg.away_score.shift().fillna(0)).clip(lower=0)
key = df.game_id + "|" + df.period.astype(str) + "|" + df[L].agg("|".join, axis=1) + "|" + df.state.astype(str) + df.sgn.astype(str)
df["seg"] = (key != key.shift()).cumsum(); df["li_dur"] = df.LI*df.dur
seg = df.groupby("seg").agg(game_id=("game_id","first"), period=("period","first"), ht=("ht","first"), at=("at","first"),
    state=("state","first"), sgn=("sgn","first"), m0=("m","first"), g0=("gsec","first"), wp0=("wp","first"),
    dur=("dur","sum"), dh=("dh","sum"), da=("da","sum"), ph=("ph","sum"), pa=("pa","sum"), wpa_h=("wpa_h","sum"), li_dur=("li_dur","sum"),
    **{c: (c, "first") for c in L}).reset_index(drop=True)
seg["season"] = season
games = df.groupby("game_id").agg(date=("date","first"), ht=("ht","first"), at=("at","first"), hs=("home_score","last"), as_=("away_score","last"), nper=("period","max"))
first = seg[seg.period == 1].groupby("game_id").first()
starters = {(gid, s): set(r[c]) for gid, r in first.iterrows() for s, c in (("h", H), ("a", A))}
cal = df.groupby(pd.cut(df.wp, [0, .1, .3, .5, .7, .9, 1.0001], include_lowest=True), observed=True).agg(pred=("wp","mean"), act=("home_win","mean"))
info = {"season": season, "games": int(len(games)), "events": int(len(df)), "segments": int(len(seg)), "pace": round(pace, 1), "home_win_pct": round(float((last.home_score > last.away_score).mean()), 3),
        "wp_coef": [round(float(c), 4) for c in w], "wp_max_calib_gap": round(float((cal.pred - cal.act).abs().max()), 3), "secs": round(time.time() - t0)}
pickle.dump({"seg": seg, "games": games, "starters": starters, "info": info}, open(OUT, "wb"))
print(info, flush=True)
