"""Step 2: build rows -> win probability -> leverage -> stints. Writes work/*.pkl"""
import numpy as np, pandas as pd, pickle, os, sys
from load import load, validate
from wp import WPModel, cv_report, li_raw

OUT = 'work'; os.makedirs(OUT, exist_ok=True)
df = load(os.environ.get('PBP_CSV', 'raw/2024-2025_combined_stats.csv'))
n = len(df)
AC = ['a1','a2','a3','a4','a5']; HC = ['h1','h2','h3','h4','h5']

# ---------- home / away team codes ----------
pl = df.player.astype(object).values
hset = df[HC].astype(object).values; aset = df[AC].astype(object).values
has_p = df.player.notna().values & df.team.notna().values
ish = (hset == pl[:, None]).any(1) & has_p; isa = (aset == pl[:, None]).any(1) & has_p
tm = pd.DataFrame({'g': df.game_id.values, 'team': df.team.values, 'ish': ish, 'isa': isa})
home = tm[tm.ish].groupby('g').team.agg(lambda x: x.value_counts().index[0])
away = tm[tm.isa].groupby('g').team.agg(lambda x: x.value_counts().index[0])
assert (home.index == away.index).all() and (home != away).all(), 'home/away mapping failed'
df['home_team'] = df.game_id.map(home); df['away_team'] = df.game_id.map(away)
tmv = df.team.values; ev = df.event_type.values
is_h = (tmv == df.home_team.values); is_a = (tmv == df.away_team.values)

# ---------- true on-court state: free-throw rows carry the PRE-substitution lineup -> inherit ----------
cols = AC + HC
L = df[cols].astype(object).copy()
L.loc[df.event_type.values == 'free throw', :] = np.nan
L['g'] = df.game_id.values
L = L.groupby('g').ffill().drop(columns='g', errors='ignore')
L = L.fillna(df[cols].astype(object))        # safety: first row of a game etc.
L['g'] = df.game_id.values; L = L.groupby('g').bfill().groupby(L['g']).ffill().drop(columns='g', errors='ignore')
assert L.isna().sum().sum() == 0
# integer-code players
allp = [p for p in pd.unique(np.concatenate([L[c].values for c in cols])) if isinstance(p, str)]
pid = {p: i for i, p in enumerate(sorted(allp))}; names = np.array(sorted(allp), dtype=object)
code = np.column_stack([L[c].map(pid).values for c in cols]).astype(np.int32)
A = np.sort(code[:, :5], 1); H = np.sort(code[:, 5:], 1)

# validation: is the acting player on the floor (true state)?
act = df.player.map(pid).values; ok_mask = has_p & np.isin(ev, ['shot','turnover','rebound']) & ~np.isnan(act.astype(float))
onfl = ((code == np.nan_to_num(act, nan=-1).astype(int)[:, None]).any(1))
print(f"actor on floor (shots/TO/reb): {onfl[ok_mask].mean():.4%}  | for raw lineup columns: "
      f"{(df[cols].astype(object).values == pl[:, None]).any(1)[ok_mask].mean():.4%}")

# ---------- per-row increments ----------
g = df.game_id.values
newg = np.r_[True, g[1:] != g[:-1]]; newp = newg | np.r_[True, df.period.values[1:] != df.period.values[:-1]]
hs = df.home_score.values; as_ = df.away_score.values
dH = np.where(newg, hs, np.r_[0, np.diff(hs)]); dA = np.where(newg, as_, np.r_[0, np.diff(as_)])
dH = np.where(dH < 0, 0, dH); dA = np.where(dA < 0, 0, dA)

typ = df.type.astype(object).values
prev_team = np.r_[None, tmv[:-1]]
# offensive rebounds only (dead-ball 'team rebounds' are NOT subtracted; this reproduces league pace ~99 / ORtg ~114.7)
reb_off = (ev == 'rebound') & (typ == 'rebound offensive')
pv = np.zeros(n)
pv += (ev == 'shot') * 1.0
pv += ((ev == 'free throw') & (typ != 'free throw technical')) * 0.44
pv += (ev == 'turnover') * 1.0
pv -= reb_off * 1.0
pH = np.where(is_h, pv, 0.0); pA = np.where(is_a, pv, 0.0)

# ---------- win probability + leverage ----------
last = df.groupby('game_id').tail(1).set_index('game_id')
hw = (last.home_score > last.away_score).astype(int); y = df.game_id.map(hw).values
m = (hs - as_).astype(float); tl = df.sec_left.values.astype(float); ot = df.is_ot.values.astype(float)
ll, br, cal = cv_report(m, tl, ot, y, g)
print(f"WP model out-of-fold: logloss={ll:.4f} brier={br:.4f}"); print(cal.round(3).to_string())
wp = WPModel().fit(m, tl, ot, y)
wp_row = wp.predict(m, tl, ot)
# state BEFORE each row = previous row's post-state (period starts: own state)
def prev(a): return np.where(newp, a, np.r_[a[:1], a[:-1]])
m_pre, t_pre, ot_pre = prev(m), prev(tl), prev(ot)
li_r = li_raw(wp, m_pre, t_pre, ot_pre)
dt = np.where(newp, 0.0, df.t.values - np.r_[0, df.t.values[:-1]]); dt = np.clip(dt, 0, None)
li_norm = (li_r * dt).sum() / dt.sum(); li = li_r / li_norm
print(f"LI normaliser (avg |dWP|/possession) = {li_norm:.4f}; LI quantiles:", np.quantile(li, [.1,.5,.9,.99]).round(2))
wp_pre = prev(wp_row); dwp = np.where(newp, 0.0, wp_row - np.r_[wp_row[:1], wp_row[:-1]])

# ---------- stint ids ----------
chg = np.zeros(n, bool); chg[1:] = (A[1:] != A[:-1]).any(1) | (H[1:] != H[:-1]).any(1)
sid = np.cumsum(newp | chg) - 1
# attribute increments of a lineup-changing row to the PREVIOUS stint (events happened before the sub)
inc_sid = np.where(chg & ~newp, np.r_[0, sid[:-1]], sid)

R = pd.DataFrame({'sid': sid, 'isid': inc_sid, 'dt': dt, 'dH': dH, 'dA': dA, 'pH': pH, 'pA': pA,
                  'dwp': dwp, 'li_dt': li * dt, 'wpd': np.maximum(wp_pre, 1 - wp_pre) * dt})
inc = R.groupby('isid').agg(dur=('dt','sum'), pts_h=('dH','sum'), pts_a=('dA','sum'), poss_h=('pH','sum'),
                            poss_a=('pA','sum'), wpa_h=('dwp','sum'), li_dt=('li_dt','sum'), wpd=('wpd','sum'))
first = pd.DataFrame({'sid': sid}).reset_index().groupby('sid')['index'].agg(['first', 'last'])
S = pd.DataFrame({'game_id': g[first['first']], 'data_set': df.data_set.values[first['first']],
                  'date': df.date.values[first['first']], 'period': df.period.values[first['first']],
                  'home': df.home_team.values[first['first']], 'away': df.away_team.values[first['first']],
                  't_start': df.t.values[first['first']], 'sec_left': tl[first['first']],
                  'margin_start': m[first['first']], 'wp_start': wp_row[first['first']]}, index=first.index)
S = S.join(inc, how='left').fillna(0.0)
S['li'] = np.where(S.dur > 0, S.li_dt / S.dur.replace(0, np.nan), 1.0)
S['wp_dec'] = np.where(S.dur > 0, S.wpd / S.dur.replace(0, np.nan), 0.5)   # avg "how decided is the game"
S['garbage'] = (S.wp_dec >= 0.95)
S['Aidx'] = list(A[first['first']]); S['Hidx'] = list(H[first['first']])
keep = (S.dur > 0) | (S.poss_h + S.poss_a > 0)
S = S[keep].reset_index(drop=True)
print("stints:", len(S), "| garbage-time share of possessions:",
      round(((S.poss_h+S.poss_a)*S.garbage).sum()/(S.poss_h+S.poss_a).sum(), 4))

# sanity: possessions per team-game and pts/100
tot_p = (S.poss_h.sum() + S.poss_a.sum()) / (2 * S.game_id.nunique()); tot_pts = (S.pts_h.sum() + S.pts_a.sum()) / (S.poss_h.sum() + S.poss_a.sum()) * 100
print(f"avg possessions/team/game={tot_p:.1f}  league pts/100poss={tot_pts:.1f}")

# starters per game = lineup on the very first row
firstrow = pd.DataFrame({'g': g, 'i': np.arange(n)}).groupby('g').i.first()
starters = {gid: (set(A[i]), set(H[i])) for gid, i in firstrow.items()}
pickle.dump(dict(S=S, names=names, starters=starters, cal=cal, wp=wp, li_norm=li_norm,
                 cv=(ll, br)), open(f'{OUT}/stints.pkl', 'wb'))
# row-level frame for the entry-impact calculation
rows = pd.DataFrame({'game_id': g, 'period': df.period.values, 't': df.t.values, 'event_type': ev, 'team': tmv,
                     'entered': df.entered.astype(object).values, 'left': df.left.astype(object).values,
                     'home': df.home_team.values, 'away': df.away_team.values, 'dH': dH, 'dA': dA, 'pH': pH, 'pA': pA,
                     'dwp': dwp, 'li': li, 'wp': wp_row, 'm': m, 'sec_left': tl, 'data_set': df.data_set.values})
pickle.dump(dict(rows=rows), open(f'{OUT}/rows.pkl', 'wb'))

# ---- shot table (for style / matchup features) ----
is_shot = (ev == "shot")
dist = df.shot_distance.values.astype(float)
three = df.type.astype(str).str.startswith("3pt").values
zone = np.where(three, 2, np.where(dist <= 4, 0, 1))      # 0 rim, 1 mid/paint, 2 three
shots = dict(game_id=g[is_shot], zone=zone[is_shot], made=(df.result.values[is_shot] == "made").astype(int),
             pts=np.where(df.result.values[is_shot] == "made", np.where(three[is_shot], 3, 2), 0),
             off_home=is_h[is_shot].astype(int), A=A[is_shot], H=H[is_shot], shooter=np.nan_to_num(act[is_shot].astype(float), nan=-1).astype(int),
             team=tmv[is_shot])
pickle.dump(shots, open(f"{OUT}/shots.pkl", "wb"))
print("shots saved:", is_shot.sum())
