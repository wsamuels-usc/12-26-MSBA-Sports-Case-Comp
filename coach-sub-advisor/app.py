"""Sub Advisor: a real-time substitution recommender for coaches.  Run:  streamlit run app.py"""
import html, json, os, sys
import pandas as pd, streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'src'))
from engine import Advisor, TEAM_NAMES  # noqa: E402

DATA = os.path.join(HERE, 'data')
st.set_page_config(page_title='Sub Advisor', page_icon='🏀', layout='wide', initial_sidebar_state='collapsed')
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1200px}
.hdr{display:flex;align-items:center;gap:16px;background:linear-gradient(90deg,#1F1A17,#3B2A1C);color:#fff;
     padding:14px 22px;border-radius:10px;border-bottom:6px solid #E8590C;margin-bottom:14px}
.hdr .ball{font-size:2.2rem;line-height:1}
.hdr .t{font-size:1.7rem;font-weight:800;letter-spacing:.02em}
.hdr .s{opacity:.8;font-size:.95rem}
.sec{border-bottom:3px solid #E8590C;padding-bottom:4px;margin:22px 0 12px 0;font-weight:800;letter-spacing:.06em;text-transform:uppercase;font-size:1.05rem}
.lbl{font-weight:700;padding-top:6px}
.verdict{border-left:10px solid var(--c);padding:14px 20px;border-radius:8px;background:rgba(127,127,127,.09);margin:4px 0 10px 0}
.chip{display:inline-block;padding:2px 12px;border-radius:999px;font-weight:700;color:#fff;background:var(--c);font-size:.85rem;margin-right:10px;letter-spacing:.03em}
.big{font-size:2rem;font-weight:800;line-height:1.25;margin:8px 0 2px 0}
.soft{opacity:.75}
.cand{border:1px solid rgba(127,127,127,.35);border-radius:10px;padding:14px;min-height:170px}
.cand.best{border:2px solid #E8590C;background:rgba(232,89,12,.08)}
.cand .nm{font-weight:700;font-size:1.05rem}
.cand .num{font-size:1.8rem;font-weight:800;margin:4px 0}
.up{color:#1f9d55;font-weight:600}.down{color:#c0392b;font-weight:600}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_advisor():
    return Advisor(DATA)


A = get_advisor()
VAL = json.load(open(os.path.join(DATA, 'validation.json')))
esc = html.escape
COLORS = {'SUB NOW': '#1f9d55', 'LEAN SUB': '#d99a00', 'HOLD': '#7f8c8d'}
arrow = lambda v: f'<span class="{"up" if v >= 0 else "down"}">{"▲" if v >= 0 else "▼"} {abs(v):.1f}</span>'

st.markdown('<div class="hdr"><div class="ball">🏀</div><div><div class="t">Sub Advisor</div>'
            '<div class="s">Who comes in, who comes out, and what it is worth to your win chance</div></div></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------ controls (all at the top)
PH = 'Select a team…'
teams = A.teams()
fmt = lambda c: c if c == PH else TEAM_NAMES.get(c, c)


def lineup_row(label, roster, key):
    a, b = st.columns([1, 7])
    a.markdown(f'<div class="lbl">{label}</div>', unsafe_allow_html=True)
    return b.multiselect(label, roster, default=[], max_selections=5, key=key, label_visibility='collapsed', disabled=not roster)


c1, c2 = st.columns(2)
team = c1.selectbox('Your team', [PH] + teams, format_func=fmt)
opp_team = c2.selectbox('Opponent', [PH] + [t for t in teams if t != team], format_func=fmt)
my_roster = list(A.roster(team).player) if team != PH else []
opp_roster = list(A.roster(opp_team).player) if opp_team != PH else []
five = lineup_row('Your five', my_roster, f'five_{team}')
opp_five = lineup_row('Their five', opp_roster, f'opp_{opp_team}')

t1, t2, t3 = st.columns(3)
margin = t1.number_input('Your lead (negative = trailing)', min_value=-40, max_value=40, value=0, step=1)
period = t2.selectbox('Period', [1, 2, 3, 4, 5], index=3, format_func=lambda p: 'OT' if p == 5 else f'Q{p}')
cmax = 5.0 if period == 5 else 12.0
clock = t3.slider('Minutes left in period', 0.0, cmax, min(5.0, cmax), 0.5, key=f'clock_{period == 5}')

if not (team != PH and opp_team != PH and len(five) == 5 and len(opp_five) == 5):
    st.info('Choose both teams and five players for each lineup to see the recommendation.')
    st.stop()

with st.expander('More options'):
    unavailable = st.multiselect('Unavailable (injured or fouled out)', [p for p in my_roster if p not in five])
    keep = st.multiselect('Keep on the floor (do not sub out)', five)
    only = st.multiselect('Only consider resting these players', [p for p in five if p not in keep])

res = A.recommend(team, five, opp_five, margin, period, clock, unavailable=unavailable, only_replace=only, keep=keep)
S = res['swaps']
if S.empty:
    st.warning('No valid substitutions with these settings. Loosen the options above.')
    st.stop()
best = S.iloc[0]
verdict, vtext = A.verdict(best, res['sit'])

# ------------------------------------------------------------------------------ recommendation (on top of the comparison)
st.markdown('<div class="sec">Recommendation</div>', unsafe_allow_html=True)
color = COLORS[verdict]
if verdict == 'HOLD':
    head, sub = 'Keep your current five', vtext
else:
    head = f'<b>{esc(best.inn)}</b> in for <b>{esc(best.out)}</b>'
    sub = f'+{best.dwp:.1f}% win chance over the next {res["H_min"]:.0f} minutes'
st.markdown(f'<div class="verdict" style="--c:{color}"><span class="chip">{verdict}</span>'
            f'<span class="soft">Confidence: {A.confidence(best.p_better)}</span>'
            f'<div class="big">{head}</div><div class="soft">{sub}</div></div>', unsafe_allow_html=True)
if verdict != 'HOLD':
    for line in A.reasons(best, res):
        st.markdown(f'- {line}')
    st.markdown(f'**Expected edge vs their five:** {res["edge_now"]:+.1f} → **{best.edge_after:+.1f}** points per 100 possessions')
    nxt = S[~((S.inn == best.inn) | (S.out == best.out))].head(3)
    if len(nxt):
        st.markdown('**Other good options**')
        for _, r in nxt.iterrows():
            st.markdown(f'- {r.inn} for {r.out}: {r.dwp:+.1f}% ({A.confidence(r.p_better)} confidence)')
elif res['sit']['li'] >= 0.3:
    st.caption(f'Closest alternative: {best.inn} for {best.out} ({best.dwp:+.1f}%, {A.confidence(best.p_better)} confidence), too small to act on.')

with st.expander('Show the numbers'):
    t = S.head(10).copy()
    t['sure'] = (t.p_better * 100).round(0).astype(int).astype(str) + '%'
    st.dataframe(t.rename(columns={'out': 'Sub out', 'inn': 'Sub in', 'd_off': 'Scoring change', 'd_def': 'Defense change', 'gain': 'Net change /100',
                                   'dwp': 'Win chance %', 'sure': 'Chance it is an upgrade', 'slope_pct': '% win per point'})[
        ['Sub out', 'Sub in', 'Scoring change', 'Defense change', 'Net change /100', 'Win chance %', 'Chance it is an upgrade', '% win per point']].round(2),
        hide_index=True, use_container_width=True)
    V = res['V'].loc[res['five'] + res['bench']].copy(); V['role'] = ['On floor'] * 5 + ['Bench'] * len(res['bench'])
    V['net'] = V.off + V['def']
    st.dataframe(V.rename_axis('Player').reset_index().rename(columns={'role': 'Role', 'off': 'Scoring impact', 'def': 'Defense impact', 'net': 'Net', 'sd': '± uncertainty', 'poss': 'Possessions'})[
        ['Player', 'Role', 'Scoring impact', 'Defense impact', 'Net', '± uncertainty', 'Possessions']].round(2), hide_index=True, use_container_width=True)
    li = res['sit']
    st.caption(f'Impact = points per 100 possessions, adjusted for teammates and opponents. In this spot the game\'s leverage is {li["li"]:.1f}x an average possession, '
               f'so ratings are {li["lam"]:.0%} weighted toward performance in high-pressure possessions.')

# ------------------------------------------------------------------------------ compare bench players
st.markdown('<div class="sec">Compare bench players</div>', unsafe_allow_html=True)
outs = list(dict.fromkeys(S.out))
k1, k2 = st.columns(2)
out_p = k1.selectbox('Who is coming out?', outs, index=0)
opts = list(S[S.out == out_p].inn)
cands = k2.multiselect('Compare these bench players (up to 4)', opts, default=opts[:4], max_selections=4, key=f'cmp_{team}_{out_p}')
if len(cands) < 2:
    st.info('Pick at least two bench players to compare.')
else:
    C, notes = A.compare(res, out_p, cands)
    cols = st.columns(len(C))
    for k, (col, (_, r)) in enumerate(zip(cols, C.iterrows())):
        small = '<div class="soft">Small sample</div>' if r.poss_in < 400 else ''
        klass = 'best' if k == 0 else ''
        rank = 'Best option' if k == 0 else '#' + str(k + 1)
        col.markdown(f'<div class="cand {klass}"><div class="soft">{rank}</div>'
                     f'<div class="nm">{esc(r.inn)}</div><div class="num">{r.dwp:+.1f}%</div>'
                     f'<div class="soft">win chance, next {res["H_min"]:.0f} min</div><br>'
                     f'Scoring {arrow(r.d_off)}<br>Defense {arrow(r.d_def)}<br>'
                     f'<span class="soft">Chance upgrade: {r.p_better:.0%}</span>{small}</div>', unsafe_allow_html=True)
    st.markdown(f'*Compared with {esc(out_p)}. Arrows show points per 100 possessions better (▲) or worse (▼) than him.*')
    st.markdown('**Why this order**')
    for n in notes:
        st.markdown(f'- {n}')
    with st.expander('Show the numbers', expanded=False):
        st.dataframe(C.rename(columns={'inn': 'Player', 'd_off': 'Scoring change', 'd_def': 'Defense change', 'gain': 'Net change /100', 'dwp': 'Win chance %',
                                       'p_better': 'Chance upgrade', 'poss_in': 'Possessions'})[['Player', 'Scoring change', 'Defense change', 'Net change /100', 'Win chance %', 'Chance upgrade', 'Possessions']].round(2),
                     hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------ how this works (dropdown at the very bottom)
with st.expander('How this works'):
    st.markdown(f"""
**What the advisor does.** It looks at every legal swap (one of your five out, one available bench player in) and ranks them by **win-chance upside**: how many points per 100 possessions the swap gains, turned into win probability using the current score and clock.

**What a player's rating is.** Scoring and defense impact in points per 100 possessions, estimated league-wide from {A.meta['games']:,} games with the full on-court lineup on every play, adjusted for teammates and opponents and shrunk toward average so small samples are not over-trusted. In tight, late games the ratings lean on performance in high-pressure possessions.

**How sure it is.** Every rating carries an uncertainty. "Chance it is an upgrade" is the probability, given that uncertainty, that the incoming player really is better than the one coming out.
- SUB NOW: upside of at least 1.0% win chance and at least 80% sure.
- LEAN SUB: at least 0.5% and 70% sure.
- Otherwise HOLD. Early in games and with comfortable leads, upsides are small, so most answers are LEAN or HOLD; tight late games are where SUB NOW appears.

**What the opposing lineup does (and doesn't).** It sets your expected edge, which feeds the win-chance math. We tested whether *specific* lineups change who the best sub is, and the data says no. On held-out games, none of these made predictions better than player value alone (lower error is better; baseline {VAL['mse_additive']:.1f}):
""")
    rows = [{'Idea tested': t['idea'], 'Held-out error': ('n/a' if t['mse'] is None else f"{t['mse']:.1f}"), 'Result': t['verdict']} for t in VAL['tests']]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("""
So the tool does not claim "player X is better against *this* lineup." If you have film-based reasons (a matchup you want to attack, a mismatch to hide), use *More options* (keep a player on the floor, or only consider resting certain players) and make the call yourself.

**Limits.** One season of data: individual ratings are noisy, which is why every recommendation carries a confidence level. Because the advisor picks the best of many possible swaps, the top option's upside is on average a little optimistic. Fatigue, foul trouble, and injuries are not modeled; use *More options*. Star players with modest one-season ratings may be recommended out; lock them with *Keep on the floor*.
""")
