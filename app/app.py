"""Sixth Man Advantage: bench-player evaluation dashboard (demo after Phase 2).

Run: ``streamlit run app/app.py``

Layout follows SPEC section 4: five tabs, one main table or chart each, and a shared sidebar whose filters carry over
between tabs. Everything shown is computed from the pipeline's filter table. Views that need the win-probability
model (Phase 3) or RAPM/LBV (Phase 4) show a clear placeholder instead of a guess.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import data  # noqa: E402
from src import config  # noqa: E402
from src.rates import METRICS, ZONES, percentile  # noqa: E402

st.set_page_config(page_title="Sixth Man Advantage", page_icon="🏀", layout="wide")

ACCENT = "#2f6fdb"  # one accent color everywhere; meaning never relies on red/green
st.markdown(f"""
<style>
  .filters-line {{ color: #6b7280; font-size: 0.9rem; margin: -0.4rem 0 0.8rem 0; }}
  .pbar {{ display: grid; grid-template-columns: minmax(150px, 1.4fr) 70px 2fr 52px; gap: 8px;
           align-items: center; margin: 4px 0; font-size: 0.9rem; }}
  .pbar .track {{ background: rgba(128,128,128,0.18); border-radius: 4px; height: 12px; position: relative; }}
  .pbar .fill {{ background: {ACCENT}; border-radius: 4px; height: 12px; }}
  .pbar .mid {{ position: absolute; left: 50%; top: -2px; width: 1px; height: 16px; background: rgba(128,128,128,0.7); }}
  .pbar .val {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pbar .pct {{ color: #6b7280; font-variant-numeric: tabular-nums; }}
  .pbar.small {{ opacity: 0.45; }}
  .card-h {{ font-weight: 600; margin: 0.6rem 0 0.2rem 0; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------ helpers
def fmt(key: str, value) -> str:
    """Format a metric value with its registered format ('–' for missing)."""
    if value is None or pd.isna(value):
        return "–"
    return METRICS[key].fmt.format(value)


def label_of(key: str) -> str:
    return METRICS[key].label


def placeholder(phase: str, what: str) -> None:
    """Uniform 'coming later' box so unfinished views are obvious and never look like real numbers."""
    st.info(f"**Coming in {phase}.** {what}", icon="🛠️")


def filters_line(f: data.Filters) -> str:
    """Short line describing the active filters (SPEC 4: shown at the top of every tab)."""
    inv = lambda d, v: next(k for k, x in d.items() if x == v)  # noqa: E731
    parts = [f.season, f.team]
    if f.role == "Bench-eligible":
        parts.append(f"Bench-eligible (≥{f.bench_cutoff:.0%} of games off the bench, {config.MIN_GP}+ GP, "
                     f"{config.MIN_MPG:.0f}+ MPG; bench games only)")
    else:
        parts.append(f.role)
    parts.append("All game situations (garbage time not yet excluded)")
    for d, v, name in [(data.OPP_LINEUP, f.opp_lineup, "Opponent"), (data.OPP_DEF, f.opp_def, "Opp. defense"),
                       (data.OWN_LINEUP, f.own_lineup, "Own lineup")]:
        if v is not None:
            parts.append(f"{name}: {inv(d, v).lower()}")
    parts.append(f"min {f.min_minutes} min")
    return " · ".join(parts)


def show_filters(f: data.Filters) -> None:
    st.markdown(f"<div class='filters-line'>{filters_line(f)}</div>", unsafe_allow_html=True)


def pct_bars(row: pd.Series, keys: list[str], peer_pool: pd.DataFrame, small: bool = False) -> str:
    """HTML percentile bars: label · value · bar (percentile vs. peers, tick at the median) · percentile."""
    html = []
    for k in keys:
        m = METRICS[k]
        v = row.get(k)
        p = percentile(pd.Series([v]), peer_pool[k], m.higher_is_better).iloc[0] if k in peer_pool else float("nan")
        width = 0 if pd.isna(p) else max(p, 2)
        ptxt = "–" if pd.isna(p) else f"{p:.0f}th"
        html.append(f"<div class='pbar{' small' if small else ''}' title='{m.definition}'>"
                    f"<div>{m.label}</div><div class='val'>{fmt(k, v)}</div>"
                    f"<div class='track'><div class='fill' style='width:{width:.0f}%'></div><div class='mid'></div></div>"
                    f"<div class='pct'>{ptxt}</div></div>")
    return "".join(html)


def player_options(t: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """'Name (TEAM)' -> (player_id, team), sorted by name."""
    s = t.sort_values("label")
    return {lab: idx for lab, idx in zip(s["label"], s.index)}


# ------------------------------------------------------------------------------------------------ sidebar
def sidebar() -> data.Filters:
    """Shared filters (SPEC 4). Season, team and role are always visible; context filters sit in an expander."""
    sb = st.sidebar
    sb.title("Sixth Man Advantage")
    sb.caption("Bench-player value for GMs and coaches")
    seasons = data.available_seasons()
    season = sb.selectbox("Season", seasons, help="One season is processed so far (2023-24). Season ranges arrive "
                                                  "when more seasons are built.")
    teams = sorted(data.load_season(season)["roles"]["team"].unique())
    team = sb.selectbox("Team", ["All teams"] + teams)
    role = sb.radio("Player role", data.ROLES, help="Bench-eligible: at or above the bench-% cutoff, 40+ games and "
                                                    "15+ minutes per game for that team. Starters: same minimums, "
                                                    "below the cutoff. Starters stay in as the comparison baseline.")
    cutoff = sb.slider("Bench-% cutoff", 0, 100, int(config.BENCH_PCT_MIN * 100), 5,
                       help="Share of games off the bench needed to count as a bench player.") / 100
    min_min = sb.number_input("Minimum minutes (in the selected context)", 0, 3000, 200, 50)
    with sb.expander("Game context", expanded=False):
        st.selectbox("Game situation", ["All (garbage time not yet excluded)"], disabled=True,
                     help="Clutch, high-leverage, bench-unit stretch, score-state, home/away and back-to-back "
                          "situations come with the win-probability model (Phase 3).")
        st.caption("Game situations arrive in Phase 3.")
        opp = st.selectbox("Opponent lineup", list(data.OPP_LINEUP),
                           help="How many of the opponent's starters (that game) are on the floor.")
        opp_def = st.selectbox("Opponent defense", list(data.OPP_DEF),
                               help="Opponent's season defensive rating, leaving out its games against the "
                                    "player's own team. 'Strong / weak defenders on the floor' needs RAPM (Phase 4).")
        own = st.selectbox("Own lineup", list(data.OWN_LINEUP),
                           help="How many of his own team's starters are on the floor with him (not counting him).")
    sb.caption("Raw on/off and production only. Lineup-adjusted impact (RAPM) and the LBV ranking come in Phase 4.")
    return data.Filters(season=season, team=team, role=role, bench_cutoff=cutoff, min_minutes=int(min_min),
                        opp_lineup=data.OPP_LINEUP[opp], opp_def=data.OPP_DEF[opp_def], own_lineup=data.OWN_LINEUP[own])


# ------------------------------------------------------------------------------------------------ tabs
def tab_rankings(f: data.Filters, t_all: pd.DataFrame) -> None:
    st.subheader("Preliminary: raw on/off, not adjusted for opponents")
    show_filters(f)
    placeholder("Phase 4", "The headline ranking, Leverage-Weighted Bench Value (LBV), replaces this table once "
                           "RAPM and the win-probability model exist.")
    t = data.filter_players(t_all, f).sort_values("net_onoff", ascending=False)
    if t.empty:
        st.warning("No players match these filters. Lower the minimum minutes or widen the context.")
        return
    cols = ["net_onoff", "off_onoff", "def_onoff", "share_vs_starters", "minutes", "poss_on"]
    view = pd.DataFrame({
        "Player": t["display_name"], "Team": t.index.get_level_values("team"),
        "Bench %": 100 * t["bench_pct"], "MPG": t["MPG"],
        **{label_of(k): t[k] * (100 if k == "share_vs_starters" else 1) for k in cols},
    }).reset_index(drop=True)
    small = (t["poss_on"] < config.MIN_POSSESSIONS).to_numpy()
    styled = view.style.apply(lambda r: ["color: #9ca3af" if small[r.name] else "" for _ in r], axis=1)
    cfg = {
        "Bench %": st.column_config.NumberColumn(format="%.0f%%", help="Share of his games (this team) off the bench."),
        "MPG": st.column_config.NumberColumn(format="%.1f", help="Minutes per game, all games for this team."),
        **{label_of(k): st.column_config.NumberColumn(
            format={"share_vs_starters": "%.0f%%", "minutes": "%d", "poss_on": "%d"}.get(k, "%+.1f"),
            help=METRICS[k].definition) for k in cols},
    }
    st.caption("Click a row to open that player in **Player Profile** and **Situations**. Sorted by net on/off. "
               f"Grey rows have fewer than {config.MIN_POSSESSIONS} possessions in this context. Positive = better "
               "for every on/off column. Watch the starters column: low shares usually inflate raw on/off.")
    ev = st.dataframe(styled, column_config=cfg, hide_index=True, use_container_width=True, height=560,
                      on_select="rerun", selection_mode="single-row", key="rank_table")
    sel = ev.selection.rows if ev and hasattr(ev, "selection") else []
    if sel:
        key, lab = t.index[sel[0]], t.iloc[sel[0]]["label"]
        if st.session_state.get("_last_rank_pick") != key:  # apply a click once, so the pickers stay changeable
            st.session_state["_last_rank_pick"] = key
            st.session_state["player_key"] = key
            st.session_state["profile_player"] = lab
            st.session_state["situations_player"] = lab
        st.success(f"Selected **{lab}**. Open the Player Profile or Situations tab.")


def _pick_player(t_all: pd.DataFrame, f: data.Filters, key: str) -> tuple[str, str] | None:
    """Player selector shared by Profile and Situations; defaults to the row clicked in Bench Rankings."""
    pool = data.filter_players(t_all, f)
    if pool.empty:
        pool = t_all[t_all["minutes"] > 0]
    opts = player_options(pool)
    default = st.session_state.get("player_key")
    labels = list(opts)
    if st.session_state.get(key) not in labels:  # filters changed and the old pick dropped out
        st.session_state.pop(key, None)
    idx = next((i for i, lab in enumerate(labels) if opts[lab] == default), 0)
    choice = st.selectbox("Player", labels, index=idx, key=key)
    return opts.get(choice)


def tab_profile(f: data.Filters, t_all: pd.DataFrame) -> None:
    st.subheader("Player Profile")
    show_filters(f)
    c1, c2 = st.columns([3, 1])
    with c1:
        pk = _pick_player(t_all, f, "profile_player")
    with c2:
        st.selectbox("Season", [f.season], key="profile_season",
                     help="Each season's profile appears here as more seasons are processed.")
    if pk is None:
        return
    row = t_all.loc[pk]
    group_peers = data.peers(t_all, f, "bench")
    small = row["poss_on"] < config.MIN_POSSESSIONS
    role = {"bench": "bench-eligible", "starter": "starter", "other": "below the games/minutes minimums"}[row["group"]]
    st.markdown(f"### {row['display_name']} · {pk[1]}")
    st.caption(f"{row['GP']:.0f} games, {row['bench_pct']:.0%} off the bench, {row['MPG']:.1f} MPG · {role}"
               + (" · numbers use bench games only" if row["group"] == "bench" else "")
               + f" · {row['minutes']:,.0f} minutes and {row['poss_on']:,.0f} possessions in this context")
    st.caption("Season-by-season trend: appears once more than one season is processed (only 2023-24 so far).")
    if small:
        st.warning(f"Fewer than {config.MIN_POSSESSIONS} possessions in this context: treat every number as noise.")

    s_imp, s_press, s_opp, s_prod = st.tabs(["Impact", "Pressure moments", "Opponents", "Production"])
    with s_imp:
        st.markdown("**Does the team win when he plays?** Raw on/off, percentiles vs. bench-eligible peers")
        st.markdown(pct_bars(row, ["net_onoff", "off_onoff", "def_onoff", "net_on", "share_vs_starters"],
                             group_peers, small), unsafe_allow_html=True)
        placeholder("Phase 4", "Lineup-adjusted impact (RAPM: offense, defense, net), shown next to raw on/off so you "
                               "can see when raw numbers are inflated by playing against benches.")
    with s_press:
        placeholder("Phase 3", "Clutch vs. non-clutch and high- vs. low-leverage splits need the win-probability "
                               "model. Lineup-adjusted versions follow in Phase 4.")
    with s_opp:
        st.markdown("**Does he hold up against good teams and starters?** Team net rating with him on, by opponent")
        sp = data.splits_for_player(f, *pk)
        sp = sp[sp["Filter"].isin(["Opponent lineup", "Opponent defense"])]
        _opponent_chart(sp)
    with s_prod:
        st.markdown("**How does he produce?** Percentiles vs. bench-eligible peers")
        main = ["ts", "rts", "usg", "pts75", "unassisted_share", "ast_pct", "tov_pct", "drb_pct", "stl_pct", "blk_pct"]
        st.markdown(pct_bars(row, main, group_peers, small), unsafe_allow_html=True)
        with st.expander("More: shooting detail, shot zones, rebounding and fouls"):
            more = ["efg", "fg3a_rate", "ft_rate", "ast75", "ast_tov", "orb_pct", "pf75", "charges75"]
            st.markdown(pct_bars(row, more, group_peers, small), unsafe_allow_html=True)
            _zone_chart(row)


def _opponent_chart(sp: pd.DataFrame) -> None:
    """Bar chart of on-court net rating by opponent option, with possession counts; small samples faded."""
    sp = sp[sp["Option"] != "All"].copy()
    if sp.empty:
        st.caption("No possessions in these splits.")
        return
    sp["Sample"] = sp["poss_on"].map(lambda p: "OK" if p >= config.MIN_POSSESSIONS else f"<{config.MIN_POSSESSIONS} poss.")
    sp["label"] = sp["Option"] + "  (" + sp["poss_on"].map("{:,.0f}".format) + " poss.)"
    chart = alt.Chart(sp).mark_bar(color=ACCENT).encode(
        y=alt.Y("label:N", sort=None, title=None),
        x=alt.X("net_on:Q", title="Team net rating with him on (pts per 100)"),
        opacity=alt.condition(alt.datum.Sample == "OK", alt.value(1.0), alt.value(0.35)),
        row=alt.Row("Filter:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
        tooltip=[alt.Tooltip("Option"), alt.Tooltip("net_on:Q", format="+.1f", title="Net with him on"),
                 alt.Tooltip("net_onoff:Q", format="+.1f", title="Net on/off"),
                 alt.Tooltip("poss_on:Q", format=",.0f", title="Possessions")],
    ).properties(height=90).resolve_scale(y="independent")
    st.altair_chart(chart, use_container_width=True)
    st.caption(f"Faded bars: fewer than {config.MIN_POSSESSIONS} possessions. Raw numbers; opponent-adjusted "
               "versions (RAPM vs. majority-starter and all-bench lineups) arrive in Phase 4.")


def _zone_chart(row: pd.Series) -> None:
    """Points per shot by zone, bar width = share of his attempts."""
    z = pd.DataFrame([{"Zone": name, "Points per shot": row[f"{k}_pps"], "Share of attempts": row[f"{k}_share"],
                       "FG%": row[f"{k}_fg"], "Attempts": row[f"{k}_fga"]} for k, name in ZONES.items()])
    st.markdown("**Points per shot by zone** (label = share of his attempts)")
    base = alt.Chart(z).encode(y=alt.Y("Zone:N", sort=list(ZONES.values()), title=None))
    bars = base.mark_bar(color=ACCENT).encode(
        x=alt.X("Points per shot:Q", scale=alt.Scale(domain=[0, 1.6])),
        tooltip=["Zone", alt.Tooltip("FG%:Q", format=".1%"), alt.Tooltip("Points per shot:Q", format=".2f"),
                 alt.Tooltip("Attempts:Q", format=",.0f")])
    text = base.mark_text(align="left", dx=4).encode(x="Points per shot:Q",
                                                     text=alt.Text("Share of attempts:Q", format=".0%"))
    st.altair_chart((bars + text).properties(height=180), use_container_width=True)


def tab_compare(f: data.Filters, t_all: pd.DataFrame) -> None:
    st.subheader("Compare")
    show_filters(f)
    pool = data.filter_players(t_all, f)
    if pool.empty:
        pool = t_all[t_all["minutes"] > 0]
    opts = player_options(pool)
    default: list[str] = []
    first = st.session_state.get("player_key")
    if first is not None:
        default = [lab for lab, k in opts.items() if k == first][:1]
    picks = st.multiselect("Players (2-3)", list(opts), default=default, max_selections=3)
    vs = st.radio("Percentiles against", ["Bench-eligible peers", "Starters"], horizontal=True,
                  help="Compare to starters to tell the starter-baseline story.")
    peer_pool = data.peers(t_all, f, "bench" if vs == "Bench-eligible peers" else "starter")
    if len(picks) < 2:
        st.caption("Pick 2 or 3 players to compare side by side.")
        return
    cols = st.columns(len(picks))
    for col, lab in zip(cols, picks):
        row = t_all.loc[opts[lab]]
        small = row["poss_on"] < config.MIN_POSSESSIONS
        with col, st.container(border=True):
            st.markdown(f"#### {lab}")
            st.markdown("<div class='card-h'>Headline</div>", unsafe_allow_html=True)
            st.caption("LBV and the one-line verdict: coming in Phase 4.")
            st.caption(f"{row['minutes']:,.0f} min in context · {row['bench_pct']:.0%} of games off the bench · "
                       f"{row['MPG']:.1f} MPG")
            st.markdown("<div class='card-h'>Does the team win when he plays?</div>", unsafe_allow_html=True)
            st.markdown(pct_bars(row, ["net_onoff", "off_onoff", "def_onoff", "share_vs_starters"], peer_pool, small),
                        unsafe_allow_html=True)
            st.markdown("<div class='card-h'>Does he hold up when it matters?</div>", unsafe_allow_html=True)
            st.caption("Clutch and leverage splits: coming in Phase 3.")
            st.markdown("<div class='card-h'>How does he produce?</div>", unsafe_allow_html=True)
            st.markdown(pct_bars(row, ["rts", "usg", "unassisted_share", "ast_pct", "stl_pct"], peer_pool, small),
                        unsafe_allow_html=True)
            with st.expander("More"):
                st.markdown(pct_bars(row, ["ts", "pts75", "tov_pct", "drb_pct", "blk_pct", "fg3a_rate", "pf75"],
                                     peer_pool, small), unsafe_allow_html=True)
                sp = data.splits_for_player(f, *opts[lab])
                vs_good = sp[sp["Option"].isin(["Majority starters (3-5 on the floor)", "Top-10 team defense"])]
                st.markdown("**vs. good teams and starters** (team net with him on)")
                for _, r in vs_good.iterrows():
                    st.caption(f"{r['Option']}: {fmt('net_on', r['net_on'])} over {r['poss_on']:,.0f} possessions")
    st.caption("Bars show percentiles (tick = median). Hover a row for its definition. Faded cards have fewer than "
               f"{config.MIN_POSSESSIONS} possessions in this context.")


def tab_situations(f: data.Filters, t_all: pd.DataFrame) -> None:
    st.subheader("Situations")
    st.markdown(f"<div class='filters-line'>{f.season} · each row varies one filter, with the others set to All "
                "(sidebar context filters don't apply here)</div>", unsafe_allow_html=True)
    pk = _pick_player(t_all, f, "situations_player")
    if pk is None:
        return
    sp = data.splits_for_player(f, *pk)
    keys = ["net_on", "net_onoff", "ortg_on", "drtg_on", "ts", "usg", "poss_on"]
    view = sp[["Filter", "Option"] + keys].rename(columns={k: label_of(k) for k in keys})
    small = (sp["poss_on"] < config.MIN_POSSESSIONS).to_numpy()
    styled = view.style.apply(lambda r: ["color: #9ca3af" if small[r.name] else "" for _ in r], axis=1)
    cfg = {label_of(k): st.column_config.NumberColumn(
        format={"ts": "%.3f", "usg": "%.3f", "poss_on": "%d", "ortg_on": "%.1f", "drtg_on": "%.1f"}.get(k, "%+.1f"),
        help=METRICS[k].definition) for k in keys}
    st.markdown("**Where does he hold up and where doesn't he?** Team results with him on, by filter option")
    st.dataframe(styled, column_config=cfg, hide_index=True, use_container_width=True)
    st.caption(f"Grey rows: fewer than {config.MIN_POSSESSIONS} possessions. TS% and usage shown as decimals "
               "(0.580 = 58.0%).")
    placeholder("Phase 3", "Game-situation rows (clutch leading/trailing, high leverage, bench-unit stretch, "
                           "trailing/leading 10+ mid-game, after an opponent run, home/away, back-to-back) need the "
                           "win-probability model and game-state tags. 'Strong / weak defenders on the floor' needs "
                           "RAPM (Phase 4).")


def tab_howto() -> None:
    st.subheader("How to Read This")
    st.markdown("""
**What this demo shows.** Raw on/off and play-by-play production for every player in 2023-24, under the opponent
and lineup filters in the sidebar. It is built only from the organizers' play-by-play file.

**Why "preliminary".** Bench players mostly face other benches: in 2023-24 they faced 2.3 opposing starters on
average vs. 3.7 for starters, and only 21% of their possessions came against 4+ starters (62% for starters).
So raw on/off flatters many reserves. Every table shows *Minutes vs. opposing starters* so you can see that bias.
The opponent-adjusted number (RAPM) and the headline ranking (LBV) arrive in Phase 4.

**Bench-eligible** (per player and team): at least 50% of games off the bench (sidebar slider), 40+ games, 15+ minutes
per game. Their numbers use **only the games they came off the bench**. Everyone else uses all their games.

**On/off.** Team points per 100 possessions with him on the floor vs. on the bench, **in the games he played**.
Positive is better for all three (for defense: points allowed fell with him on).

**Filters.**
- *Opponent lineup*: how many of the opponent's starters (that game) are on the floor.
- *Opponent defense*: opponent's season defensive rating, computed without its games against the player's own team,
  split into top-10, middle-10 and bottom of the 29 possible opponents.
- *Own lineup*: how many of his team's starters are on the floor with him (not counting him).

**Possessions** end on a made shot (unless an and-1 follows), a turnover, the last made free throw of a trip, a
defensive rebound, or the end of a period. Free throws count for the lineup on the floor when the foul happened.

**Small samples.** Rows with fewer than 50 possessions are grey or faded. Shrinkage and uncertainty ranges come in Phase 4.
""")
    with st.expander("Every metric, defined"):
        st.table(pd.DataFrame([{"Metric": m.label, "Definition": m.definition,
                                "Better when": "higher" if m.higher_is_better else "lower"}
                               for m in METRICS.values()]))


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    f = sidebar()
    t_all = data.player_table(f)
    tabs = st.tabs(["Bench Rankings", "Player Profile", "Compare", "Situations", "How to Read This"])
    with tabs[0]:
        tab_rankings(f, t_all)
    with tabs[1]:
        tab_profile(f, t_all)
    with tabs[2]:
        tab_compare(f, t_all)
    with tabs[3]:
        tab_situations(f, t_all)
    with tabs[4]:
        tab_howto()


main()
