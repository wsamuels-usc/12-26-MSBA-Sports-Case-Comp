"""Sub Advisor engine (pure numpy/pandas; no Streamlit, no scikit-learn).

Ranking logic (everything here is backed by out-of-sample validation, see README):
  value of a player  = shrunk offense + defense impact (ridge RAPM, pts per 100 possessions), with a posterior sd
  situation          = blends standard and leverage-weighted impact as the moment gets tighter
  value of a swap    = value(in) - value(out); its sd comes from the two posterior sds
  win-chance upside  = pts gained over the next few minutes x win-probability per point at this score/clock
The opposing lineup sets the expected edge and the stakes. We tested style, head-to-head, opponent-quality and fatigue
interactions out-of-sample; none beat the additive model, so we do not claim player-vs-lineup matchup effects.
"""
import json, os
from math import erf, sqrt
import numpy as np, pandas as pd

TEAM_NAMES = {
    'ATL': 'Atlanta Hawks', 'BOS': 'Boston Celtics', 'BKN': 'Brooklyn Nets', 'CHA': 'Charlotte Hornets', 'CHI': 'Chicago Bulls',
    'CLE': 'Cleveland Cavaliers', 'DAL': 'Dallas Mavericks', 'DEN': 'Denver Nuggets', 'DET': 'Detroit Pistons', 'GSW': 'Golden State Warriors',
    'HOU': 'Houston Rockets', 'IND': 'Indiana Pacers', 'LAC': 'LA Clippers', 'LAL': 'Los Angeles Lakers', 'MEM': 'Memphis Grizzlies',
    'MIA': 'Miami Heat', 'MIL': 'Milwaukee Bucks', 'MIN': 'Minnesota Timberwolves', 'NOP': 'New Orleans Pelicans', 'NYK': 'New York Knicks',
    'OKC': 'Oklahoma City Thunder', 'ORL': 'Orlando Magic', 'PHI': 'Philadelphia 76ers', 'PHX': 'Phoenix Suns', 'POR': 'Portland Trail Blazers',
    'SAC': 'Sacramento Kings', 'SAS': 'San Antonio Spurs', 'TOR': 'Toronto Raptors', 'UTA': 'Utah Jazz', 'WAS': 'Washington Wizards'}

HORIZON_MIN = 4.0          # a typical stint; upside is measured over this window (capped by time left)
POSS_PER_MIN = 98.6 / 48   # possessions per team per minute
_X = np.array([-3, -2, -1, 1, 2, 3]); _P = np.array([.06, .165, .025, .025, .165, .06])
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))


class Advisor:
    def __init__(self, data_dir):
        self.P = pd.read_csv(os.path.join(data_dir, 'players.csv')).set_index('player')
        self.R = pd.read_csv(os.path.join(data_dir, 'rosters.csv'))
        self.meta = json.load(open(os.path.join(data_dir, 'meta.json')))
        self.coef = np.array(self.meta['wp_coef'])

    # ------------------------------------------------------------------ rosters
    def teams(self):
        return sorted(self.R.team.unique())

    def roster(self, team):
        r = self.R[self.R.team == team].sort_values(['starts', 'minutes'], ascending=False)
        return r

    def default_five(self, team):
        return list(self.roster(team).head(5).player)

    # ------------------------------------------------------------------ win probability / leverage (team perspective, neutral court)
    def wp(self, m, t, ot=0):
        m = np.asarray(m, float); t = np.clip(np.asarray(t, float), 0, None)
        z = m / np.sqrt(t + 1.0)
        lin = self.coef[0] * z + self.coef[1] * m + self.coef[2] * ot * z + self.coef[3] * np.sign(m) * np.log1p(np.abs(m)) * (t < 300)
        return 1 / (1 + np.exp(-lin))

    def leverage(self, m, t, ot=0):
        base = self.wp(m, t, ot); out = 0.0
        for x, p in zip(_X, _P):
            out += p * abs(float(self.wp(m + x, max(t - 14, 0), ot)) - float(base))
        return out / self.meta['li_norm']

    @staticmethod
    def time_left(period, clock_min):
        """Seconds left in regulation (or in the OT period) and OT flag. period 5 = overtime."""
        if period <= 4:
            return (4 - period) * 720 + clock_min * 60, 0
        return clock_min * 60, 1

    # ------------------------------------------------------------------ player values in the current situation
    def values(self, players, lam):
        d = self.P.reindex(players)
        off = (1 - lam) * d.orapm + lam * d.lw_orapm
        de = (1 - lam) * d.drapm + lam * d.lw_drapm
        sd = (1 - lam) * d.rapm_sd + lam * d.lw_rapm_sd
        return pd.DataFrame({'off': off, 'def': de, 'sd': sd, 'poss': d.poss_on}).fillna({'off': 0, 'def': 0, 'sd': 2.5, 'poss': 0})

    # ------------------------------------------------------------------ main recommendation
    def situation(self, margin, period, clock_min):
        t, ot = self.time_left(period, clock_min)
        li = self.leverage(margin, t, ot); lam = float(np.clip((li - 1) / 2, 0, 1))
        return dict(margin=margin, period=period, clock=clock_min, t=t, ot=ot, li=li, lam=lam)

    def recommend(self, team, five, opp_five, margin, period, clock_min, unavailable=(), only_replace=(), keep=()):
        sit = self.situation(margin, period, clock_min); lam = sit['lam']
        bench = [p for p in self.roster(team).player if p not in five and p not in unavailable]
        outs = [p for p in five if p not in keep and (not only_replace or p in only_replace)]
        V = self.values(list(five) + bench + list(opp_five), lam)
        net = V.off + V['def']
        edge_now = float(net[list(five)].sum() - net[list(opp_five)].sum())
        H_min = max(min(HORIZON_MIN, sit['t'] / 60.0), 0.5); H_poss = H_min * POSS_PER_MIN
        rows = []
        for o in outs:
            for i in bench:
                d_off = V.off[i] - V.off[o]; d_def = V['def'][i] - V['def'][o]; gain = d_off + d_def
                sd = sqrt(V.sd[i] ** 2 + V.sd[o] ** 2)
                m_mid = margin + 0.5 * (edge_now + gain) * H_poss / 100.0
                slope = float((self.wp(m_mid + 1, sit['t'], sit['ot']) - self.wp(m_mid - 1, sit['t'], sit['ot'])) / 2)
                dwp = gain * H_poss / 100.0 * slope * 100.0           # percentage points of win probability
                rows.append(dict(out=o, inn=i, d_off=d_off, d_def=d_def, gain=gain, sd=sd, p_better=Phi(gain / sd),
                                 slope_pct=slope * 100, dwp=dwp, poss_in=V.poss[i], edge_after=edge_now + gain))
        S = pd.DataFrame(rows).sort_values('dwp', ascending=False).reset_index(drop=True) if rows else pd.DataFrame()
        return dict(sit=sit, V=V, edge_now=edge_now, H_min=H_min, swaps=S, five=list(five), opp=list(opp_five), bench=bench)

    # ------------------------------------------------------------------ verdict + plain-language reasons
    @staticmethod
    def verdict(best, sit=None):
        if best is None: return 'HOLD', 'No available substitute improves this group.'
        if sit is not None and sit['li'] < 0.3: return 'HOLD', 'The game is effectively decided: no substitution moves the win chance.'
        if best.dwp >= 1.0 and best.p_better >= 0.80: return 'SUB NOW', 'Clear upgrade'
        if best.dwp >= 0.5 and best.p_better >= 0.70: return 'LEAN SUB', 'Modest upgrade'
        if best.p_better >= 0.70: return 'HOLD', f'A sub here barely moves your win chance ({best.dwp:+.1f}%).'
        return 'HOLD', 'No clear upgrade: your current five is fine.'

    @staticmethod
    def confidence(p):
        p = round(p, 2)
        return 'High' if p >= 0.80 else 'Medium' if p >= 0.65 else 'Low'

    @staticmethod
    def pressure(li):
        return 'High-pressure moment' if li >= 1.6 else 'Normal-pressure moment' if li >= 0.8 else 'Low-pressure moment'

    def reasons(self, s, res):
        sit = res['sit']; o, i = s.out, s.inn; r = []
        r.append(f"**{i}** rates **{s.gain:+.1f} points per 100 possessions** better than {o} right now.")
        if s.d_off > 0.3 and s.d_def > 0.3:
            r.append(f"The gain comes at both ends: scoring {s.d_off:+.1f}, defense {s.d_def:+.1f}.")
        else:
            (k1, v1), (k2, v2) = sorted([('scoring', s.d_off), ('defense', s.d_def)], key=lambda kv: -kv[1])
            if v2 <= -0.3: r.append(f"It is all {k1} ({v1:+.1f}); you give up {abs(v2):.1f} on {k2}.")
            else: r.append(f"Mostly {k1} ({v1:+.1f}).")
        r.append(f"{self.pressure(sit['li'])}: each point is worth about **{s.slope_pct:.1f}%** win chance, "
                 f"so this sub is worth roughly **{s.dwp:+.1f}%** over the next {res['H_min']:.0f} minutes.")
        if s.poss_in < 400:
            r.append(f"Small sample: {i} has only {s.poss_in:,.0f} possessions this season, so his rating is pulled toward average.")
        return r

    # ------------------------------------------------------------------ bench comparison for a chosen player coming out
    def compare(self, res, out_player, candidates):
        S = res['swaps']; S = S[(S.out == out_player) & (S.inn.isin(candidates))].sort_values('dwp', ascending=False).reset_index(drop=True)
        notes = []
        for k in range(1, len(S)):
            a, b = S.iloc[0], S.iloc[k]
            diff = a.gain - b.gain; sd = sqrt(a.sd ** 2 + b.sd ** 2); p = Phi(diff / sd)
            parts = []
            if abs(a.d_off - b.d_off) >= 0.4: parts.append(f"{a.d_off - b.d_off:+.1f} on scoring")
            if abs(a.d_def - b.d_def) >= 0.4: parts.append(f"{a.d_def - b.d_def:+.1f} on defense")
            why = ', '.join(parts) if parts else 'about even on both ends'
            if p >= 0.65:
                txt = f"**{a.inn} over {b.inn}:** {diff:+.1f} per 100 better ({why}). We're about {p:.0%} sure."
            else:
                txt = f"**{a.inn} vs {b.inn}:** too close to call ({diff:+.1f} per 100; {why}). Decide on fatigue, fouls, or rotation."
            notes.append(txt)
        return S, notes
