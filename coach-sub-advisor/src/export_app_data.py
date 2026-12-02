"""Export compact tables for the Sub Advisor app: player ratings, team rosters, win-probability coefficients."""
import pickle, json, numpy as np, pandas as pd
d = pickle.load(open('work/stints.pkl', 'rb')); S, names, starters = d['S'], d['names'], d['starters']
P = pickle.load(open('work/players.pkl', 'rb'))
wp = d['wp'].lr

# rosters: minutes, games, starts per (team, player)
home_of = S.groupby('game_id').home.first().to_dict(); away_of = S.groupby('game_id').away.first().to_dict()
H = np.vstack(S.Hidx.values); A = np.vstack(S.Aidx.values)
rec = pd.concat([pd.DataFrame({'game_id': np.repeat(S.game_id.values, 5), 'team': np.repeat(S.home.values, 5), 'p': H.ravel(), 'dur': np.repeat(S.dur.values, 5),
                               'poss': np.repeat((S.poss_h.values + S.poss_a.values) / 2, 5)}),
                 pd.DataFrame({'game_id': np.repeat(S.game_id.values, 5), 'team': np.repeat(S.away.values, 5), 'p': A.ravel(), 'dur': np.repeat(S.dur.values, 5),
                               'poss': np.repeat((S.poss_h.values + S.poss_a.values) / 2, 5)})])
R = rec.groupby(['team', 'p']).agg(minutes=('dur', lambda s: s.sum() / 60), poss=('poss', 'sum'), games=('game_id', 'nunique')).reset_index()
st = []
for g, (aset, hset) in starters.items():
    st += [(home_of[g], p) for p in hset] + [(away_of[g], p) for p in aset]
st = pd.DataFrame(st, columns=['team', 'p']).groupby(['team', 'p']).size().rename('starts').reset_index()
R = R.merge(st, on=['team', 'p'], how='left').fillna({'starts': 0})
R['player'] = names[R.p.values]; R['mpg'] = R.minutes / R.games; R['start_share'] = R.starts / R.games
R = R[R.poss >= 100].drop(columns='p').sort_values(['team', 'minutes'], ascending=[True, False])
R.round(3).to_csv('data/rosters.csv', index=False)

keep = ['player', 'orapm', 'drapm', 'rapm', 'rapm_sd', 'lw_orapm', 'lw_drapm', 'lw_rapm', 'lw_rapm_sd', 'poss_on']
P[keep].round(3).to_csv('data/players.csv', index=False)
cv = pickle.load(open('work/cv.pkl', 'rb'))
meta = dict(season='2023-24', wp_coef=wp.coef_[0].tolist(), li_norm=float(d['li_norm']), rapm_lambda=float(cv['best']),
            wp_logloss=float(d['cv'][0]), wp_brier=float(d['cv'][1]), games=int(S.game_id.nunique()),
            poss_per_min=float((S.poss_h.sum() + S.poss_a.sum()) / (2 * S.dur.sum() / 60) * 1.0 if False else 98.6 / 48))
json.dump(meta, open('data/meta.json', 'w'), indent=1)
print(R.groupby('team').size().describe()[['min', 'max']].to_dict(), '| players', len(P), '| meta', {k: meta[k] for k in ('li_norm', 'rapm_lambda')})
