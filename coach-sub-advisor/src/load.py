"""Step 1: load raw play-by-play, parse clocks, and validate lineups."""
import numpy as np, pandas as pd

USECOLS = ['game_id','data_set','date','a1','a2','a3','a4','a5','h1','h2','h3','h4','h5',
           'period','away_score','home_score','remaining_time','elapsed','play_id','team',
           'event_type','entered','left','player','points','result','type','shot_distance',
           'description','opponent','num','outof']

def to_sec(s):
    p = s.str.split(':', expand=True).astype(float)
    return (p[0]*3600 + p[1]*60 + p[2]).values

def load(path):
    df = pd.read_csv(path, usecols=USECOLS, low_memory=False)
    df = df.sort_values(['game_id','play_id']).reset_index(drop=True)
    df['rem'] = to_sec(df['remaining_time'])
    el = to_sec(df['elapsed'])
    per = df['period'].values
    # cumulative game clock (seconds elapsed): 12-min quarters, 5-min overtimes
    base = np.where(per <= 4, (per-1)*720, 2880 + (per-5)*300)
    df['t'] = base + el
    # regulation seconds remaining (OT rows: remaining seconds in the OT period)
    df['sec_left'] = np.where(per <= 4, (4-per)*720 + df['rem'], df['rem'])
    df['is_ot'] = (per > 4).astype(int)
    return df

def validate(df):
    A = df[['a1','a2','a3','a4','a5']].values; H = df[['h1','h2','h3','h4','h5']].values
    na = np.array([len(set(r)) for r in A]); nh = np.array([len(set(r)) for r in H])
    bad = ((na != 5) | (nh != 5))
    print(f"rows with a lineup that is not 5 distinct players: {bad.sum()} of {len(df)} ({bad.mean():.3%})")
    last = df.groupby('game_id').tail(1)
    print("games:", df.game_id.nunique(), "| final-score sanity (min/max total pts):",
          (last.home_score+last.away_score).min(), (last.home_score+last.away_score).max())
    # score monotonic within game
    mono = df.groupby('game_id').apply(lambda g: (g.home_score.diff().fillna(0) >= 0).all() and (g.away_score.diff().fillna(0) >= 0).all())
    print("games with non-decreasing scores:", int(mono.sum()), "of", len(mono))
    return bad

if __name__ == '__main__':
    df = load("raw/2024-2025_combined_stats.csv")
    bad = validate(df)
    print(df.data_set.value_counts())
