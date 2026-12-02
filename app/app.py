"""Sixth Man Advantage: bench-player evaluation dashboard (demo after Phase 4, one season).

Run: ``streamlit run app/app.py``

Layout follows SPEC section 4: five tabs, one main table or chart each, and a shared sidebar whose filters carry over
between tabs. Raw on/off and production come from the pipeline's filter table and follow every sidebar filter.
Lineup-adjusted impact (RAPM), the headline ranking (LBV) and the shrunk situational splits are season numbers
from Phase 4; they follow the role and bench-% settings, not the game-context filters.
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
from src.situations import SITUATIONS  # noqa: E402
from src.wp_model import WPModel  # noqa: E402

st.set_page_config(page_title="Sixth Man Advantage", page_icon="🏀", layout="wide")

ACCENT = "#2f6fdb"  # one accent color everywhere; meaning never relies on red/green
MUTED = "#9ca3af"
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
  .pbar .noisy {{ color: #6b7280; font-size: 0.75rem; }}
  .card-h {{ font-weight: 600; margin: 0.6rem 0 0.2rem 0; }}
  .headline {{ font-size: 1.6rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .verdict {{ font-size: 1.0rem; margin: 0.1rem 0 0.6rem 0; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------ helpers
def fmt(key: str, value) -> str:
    """Format a metric value with its registered format ('–' for missing)."""
    if value is None or pd.isna(value):
        return "–"
    return METRICS[key].fmt.format(value)


def label_of(key: str) -> str:
    return METRICS[key].label


def filters_line(f: data.Filters) -> str:
    """Short line describing the active filters (SPEC 4: shown at the top of every tab)."""
    inv = lambda d, v: next(k for k, x in d.items() if x == v)  # noqa: E731
    parts = [f.season, f.team]
    if f.role == "Bench-eligible":
        parts.append(f"Bench-eligible (≥{f.bench_cutoff:.0%} of games off the bench, {config.MIN_GP}+ GP, "
                     f"{config.MIN_MPG:.0f}+ MPG; bench games only)")
    else:
        parts.append(f.role)
    parts.append(SITUATIONS[f.situation])
    for d, v, name in [(data.OPP_LINEUP, f.opp_lineup, "Opponent"), (data.OPP_DEF, f.opp_def, "Opp. defense"),
                       (data.OWN_LINEUP, f.own_lineup, "Own lineup")]:
        if v is not None:
            parts.append(f"{name}: {inv(d, v).lower()}")
    parts.append(f"min {f.min_minutes} min")
    return " · ".join(parts)


def show_filters(f: data.Filters) -> None:
    st.markdown(f"<div class='filters-line'>{filters_line(f)}</div>", unsafe_allow_html=True)


def pct_bars(row: pd.Series, keys: list[str], peer_pool: pd.DataFrame, small: bool = False,
             noisy: set[str] = frozenset()) -> str:
    """HTML percentile bars: label · value · bar (percentile vs. peers, tick at the median) · percentile.
    Metrics the stability check flags as noisy get a small 'noisy' tag."""
    html = []
    for k in keys:
        m = METRICS[k]
        v = row.get(k)
        p = percentile(pd.Series([v]), peer_pool[k], m.higher_is_better).iloc[0] if k in peer_pool else float("nan")
        width = 0 if pd.isna(p) else max(p, 2)
        ptxt = "–" if pd.isna(p) else f"{p:.0f}th"
        tag = " <span class='noisy'>(noisy)</span>" if k in noisy else ""
        html.append(f"<div class='pbar{' small' if small else ''}' title='{m.definition}'>"
                    f"<div>{m.label}{tag}</div><div class='val'>{fmt(k, v)}</div>"
                    f"<div class='track'><div class='fill' style='width:{width:.0f}%'></div><div class='mid'></div></div>"
                    f"<div class='pct'>{ptxt}</div></div>")
    return "".join(html)


def player_options(t: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """'Name (TEAM)' -> (player_id, team), sorted by name."""
    s = t.sort_values("label")
    return {lab: idx for lab, idx in zip(s["label"], s.index)}


def lbv_text(row: pd.Series) -> str:
    """'LBV +66 (range +5 to +118)'."""
    if pd.isna(row.get("lbv")):
        return "LBV –"
    return f"LBV {row['lbv']:+.0f} <span style='font-size:0.9rem;color:#6b7280'>(range {row['lbv_lo']:+.0f} to " \
           f"{row['lbv_hi']:+.0f})</span>"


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
        sit = st.selectbox("Game situation", list(data.SITUATION),
                           help="From our win-probability model. Garbage time (4th quarter/OT with win probability "
                                "under 3% or over 97%) is excluded from every option except 'All, including garbage "
                                "time'. Options overlap, so pick one at a time.")
        opp = st.selectbox("Opponent lineup", list(data.OPP_LINEUP),
                           help="How many of the opponent's starters (that game) are on the floor.")
        opp_def = st.selectbox("Opponent defense", list(data.OPP_DEF),
                               help="Top/middle/bottom-10: opponent's season defensive rating, leaving out its games "
                                    "against the player's own team. Strong/weak defenders: the five opponents on the "
                                    "floor average a top/bottom-quartile defensive RAPM.")
        own = st.selectbox("Own lineup", list(data.OWN_LINEUP),
                           help="How many of his own team's starters are on the floor with him (not counting him).")
        st.caption("Context filters change raw on/off and production. LBV and RAPM are season numbers.")
    return data.Filters(season=season, team=team, role=role, bench_cutoff=cutoff, min_minutes=int(min_min),
                        situation=data.SITUATION[sit], opp_lineup=data.OPP_LINEUP[opp],
                        opp_def=data.OPP_DEF[opp_def], own_lineup=data.OWN_LINEUP[own])


# ------------------------------------------------------------------------------------------------ tabs
def _select_player(key: tuple[str, str], lab: str) -> None:
    """Remember a clicked player so Profile, Situations and Compare open on him."""
    if st.session_state.get("_last_rank_pick") != key:  # apply a click once, so the pickers stay changeable
        st.session_state["_last_rank_pick"] = key
        st.session_state["player_key"] = key
        st.session_state["profile_player"] = lab
        st.session_state["situations_player"] = lab


def tab_rankings(f: data.Filters, t_all: pd.DataFrame) -> None:
    st.subheader("Bench Rankings: Leverage-Weighted Bench Value (LBV)")
    show_filters(f)
    t = data.filter_players(t_all, f).sort_values("lbv", ascending=False)
    if t.empty:
        st.warning("No players match these filters. Lower the minimum minutes or widen the context.")
        return
    st.caption("**LBV = points a player added over a replacement-level player this season**, from lineup-adjusted "
               "impact (RAPM), counting close late-game possessions more and garbage time ~0. Bars show LBV; the "
               "line is its 80% range. Bench players are judged on their bench games only.")
    top = t.head(25).reset_index()
    top["Range"] = top["lbv_lo"].map("{:+.0f}".format) + " to " + top["lbv_hi"].map("{:+.0f}".format)
    base = alt.Chart(top).encode(y=alt.Y("label:N", sort=None, title=None))
    tooltip = [alt.Tooltip("label:N", title="Player"), alt.Tooltip("lbv:Q", format="+.0f", title="LBV"),
               alt.Tooltip("Range:N"), alt.Tooltip("verdict:N", title="Verdict"),
               alt.Tooltip("rapm_net:Q", format="+.1f", title="RAPM net /100")]
    bars = base.mark_bar(color=ACCENT, opacity=0.85).encode(
        x=alt.X("lbv:Q", title="LBV (points over replacement, season)"), tooltip=tooltip)
    rng = base.mark_rule(color="#374151").encode(x="lbv_lo:Q", x2="lbv_hi:Q", tooltip=tooltip)
    title = f"Top {len(top)} by LBV" + (" (bench-eligible)" if f.role == "Bench-eligible" else "")
    st.altair_chart((bars + rng).properties(height=18 * len(top) + 30, title=title), use_container_width=True)

    cols = ["net_onoff", "share_vs_starters"]
    view = pd.DataFrame({
        "Player": t["display_name"], "Team": t.index.get_level_values("team"),
        "LBV": t["lbv"], "LBV range": t["lbv_lo"].map("{:+.0f}".format) + " to " + t["lbv_hi"].map("{:+.0f}".format),
        "Verdict": t["verdict"], label_of("rapm_net"): t["rapm_net"],
        "Raw net on/off (context)": t["net_onoff"], label_of("share_vs_starters"): 100 * t["share_vs_starters"],
        "Minutes (context)": t["minutes"], "Bench %": 100 * t["bench_pct"],
    }).reset_index(drop=True)
    small = (t["poss_on"] < config.MIN_POSSESSIONS).to_numpy()
    styled = view.style.apply(lambda r: [f"color: {MUTED}" if small[r.name] else "" for _ in r], axis=1)
    cfg = {
        "LBV": st.column_config.NumberColumn(format="%+.0f", help=METRICS["lbv"].definition),
        "LBV range": st.column_config.TextColumn(help="10th to 90th percentile of LBV over 100 bootstrap refits."),
        "Verdict": st.column_config.TextColumn(width="large", help="Impact over replacement per 100, plus the game "
                                               "situation where he stands out most (after shrinking small samples)."),
        label_of("rapm_net"): st.column_config.NumberColumn(format="%+.1f", help=METRICS["rapm_net"].definition),
        "Raw net on/off (context)": st.column_config.NumberColumn(
            format="%+.1f", help=METRICS["net_onoff"].definition + " Follows the game-context filters. Noisy: "
                                                                   "split-half reliability 0.33."),
        label_of("share_vs_starters"): st.column_config.NumberColumn(format="%.0f%%",
                                                                     help=METRICS["share_vs_starters"].definition),
        "Minutes (context)": st.column_config.NumberColumn(format="%d"),
        "Bench %": st.column_config.NumberColumn(format="%.0f%%", help="Share of his games (this team) off the bench."),
    }
    st.markdown("**All players under these filters** · click a row to open him in Player Profile and Situations")
    ev = st.dataframe(styled, column_config=cfg, hide_index=True, use_container_width=True, height=460,
                      on_select="rerun", selection_mode="single-row", key="rank_table")
    st.caption(f"Grey rows: fewer than {config.MIN_POSSESSIONS} possessions in this context. Compare RAPM with raw "
               "on/off: a big raw number with a low share of minutes vs. starters is usually inflated.")
    sel = ev.selection.rows if ev and hasattr(ev, "selection") else []
    if sel:
        key, lab = t.index[sel[0]], t.iloc[sel[0]]["label"]
        _select_player(key, lab)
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


def _split_chart(sv: pd.DataFrame, dims: list[str], title: str) -> None:
    """Shrunk on-court net per split (bars), raw value (dot) and his overall number (dashed line)."""
    x = sv[sv["split"].isin(dims)].copy()
    if x.empty:
        st.caption("No possessions in these splits.")
        return
    x["row"] = x["label"] + "  (" + x["poss"].map("{:,.0f}".format) + " poss.)"
    x["Sample"] = x["poss"].map(lambda p: "OK" if p >= config.MIN_POSSESSIONS else "small")
    tooltip = [alt.Tooltip("label:N", title="Split"), alt.Tooltip("net_shrunk:Q", format="+.1f", title="Shrunk net"),
               alt.Tooltip("net_raw:Q", format="+.1f", title="Raw net"), alt.Tooltip("poss:Q", format=",.0f",
                                                                                      title="Possessions")]
    base = alt.Chart(x).encode(y=alt.Y("row:N", sort=list(x["row"]), title=None))
    bars = base.mark_bar(color=ACCENT).encode(
        x=alt.X("net_shrunk:Q", title="Team net rating with him on (pts per 100)"),
        opacity=alt.condition(alt.datum.Sample == "OK", alt.value(0.9), alt.value(0.35)), tooltip=tooltip)
    dots = base.mark_point(color="#111827", filled=True, size=40, shape="diamond").encode(x="net_raw:Q",
                                                                                         tooltip=tooltip)
    overall = alt.Chart(x.head(1)).mark_rule(strokeDash=[4, 3], color="#6b7280").encode(x="overall:Q")
    st.markdown(f"**{title}**")
    st.altair_chart((bars + dots + overall).properties(height=26 * len(x) + 20), use_container_width=True)
    st.caption("Bars: net rating shrunk toward his overall number (dashed line), so small samples can't mislead. "
               "Diamonds: the raw number. Faded: under 50 possessions.")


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
    noisy = data.noisy_metrics(f.season)
    small = row["poss_on"] < config.MIN_POSSESSIONS
    role = {"bench": "bench-eligible", "starter": "starter", "other": "below the games/minutes minimums"}[row["group"]]
    st.markdown(f"### {row['display_name']} · {pk[1]}")
    st.markdown(f"<div class='headline'>{lbv_text(row)}</div><div class='verdict'>{row.get('verdict') or ''}</div>",
                unsafe_allow_html=True)
    st.caption(f"{row['GP']:.0f} games, {row['bench_pct']:.0%} off the bench, {row['MPG']:.1f} MPG · {role}"
               + (" · numbers use bench games only" if row["group"] == "bench" else "")
               + f" · {row['minutes']:,.0f} minutes and {row['poss_on']:,.0f} possessions in this context"
               + " · season-by-season trend appears once more seasons are processed")
    if small:
        st.warning(f"Fewer than {config.MIN_POSSESSIONS} possessions in this context: treat raw numbers as noise.")

    s_imp, s_press, s_opp, s_prod = st.tabs(["Impact", "Pressure moments", "Opponents", "Production"])
    sv = data.player_split_view(f.season, f.bench_cutoff, *pk)
    with s_imp:
        st.markdown("**Does the team win when he plays?** Percentiles vs. bench-eligible peers")
        a, b = st.columns(2)
        with a:
            st.markdown("<div class='card-h'>Lineup-adjusted (RAPM, season)</div>", unsafe_allow_html=True)
            st.markdown(pct_bars(row, ["rapm_net", "rapm_o", "rapm_d", "over_repl_100", "lbv"], group_peers,
                                 noisy=noisy), unsafe_allow_html=True)
        with b:
            st.markdown("<div class='card-h'>Raw on/off (selected context)</div>", unsafe_allow_html=True)
            st.markdown(pct_bars(row, ["net_onoff", "off_onoff", "def_onoff", "net_on", "share_vs_starters"],
                                 group_peers, small, noisy), unsafe_allow_html=True)
        ctx = data.rapm_contexts(f.season, pk[0])
        names = {"overall": "Overall", "high_lev": "High leverage", "vs_starters": "vs. majority-starter lineups",
                 "vs_bench": "vs. all-bench lineups"}
        tbl = pd.DataFrame({"Context": [names[c] for c in ctx.index], "Offense": ctx["o"], "Defense": ctx["d"],
                            "Net": ctx["net"], "Possessions (off / def)": ctx["poss_o"].map("{:,}".format)
                            + " / " + ctx["poss_d"].map("{:,}".format)}).reset_index(drop=True)
        with st.expander("RAPM by context"):
            st.dataframe(tbl, hide_index=True, use_container_width=True, column_config={
                c: st.column_config.NumberColumn(format="%+.2f") for c in ["Offense", "Defense", "Net"]})
            st.caption("Each context is fit separately and shrunk toward his overall RAPM. With one season, "
                       "cross-validation finds almost no signal beyond the overall number, so contexts barely move.")
    with s_press:
        if sv.empty:
            st.caption("No possessions.")
        else:
            _split_chart(sv, ["clutch", "leverage", "score"], "Does he hold up when it matters?")
    with s_opp:
        if not sv.empty:
            _split_chart(sv, ["opp_def", "opp_lineup"], "Does he hold up against good teams and starters?")
    with s_prod:
        st.markdown("**How does he produce?** Percentiles vs. bench-eligible peers (selected context)")
        main = ["ts", "rts", "usg", "pts75", "unassisted_share", "ast_pct", "tov_pct", "drb_pct", "stl_pct", "blk_pct"]
        st.markdown(pct_bars(row, main, group_peers, small, noisy), unsafe_allow_html=True)
        with st.expander("More: shooting detail, shot zones, rebounding and fouls"):
            more = ["efg", "fg3a_rate", "ft_rate", "fga75", "ast75", "rim_ast75", "ast_tov", "orb_pct",
                    "oreb_own_share", "pf75", "charges75"]
            st.markdown(pct_bars(row, more, group_peers, small, noisy), unsafe_allow_html=True)
            _zone_chart(row)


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


def _split_line(sv: pd.DataFrame, dim: str, value: str) -> str:
    r = sv[(sv["split"] == dim) & (sv["value"] == value)]
    if r.empty:
        return "–"
    r = r.iloc[0]
    return f"{r['label']}: {r['net_shrunk']:+.1f} ({r['poss']:,.0f} poss.)"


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
    noisy = data.noisy_metrics(f.season)
    if len(picks) < 2:
        st.caption("Pick 2 or 3 players to compare side by side.")
        return
    cols = st.columns(len(picks))
    for col, lab in zip(cols, picks):
        pk = opts[lab]
        row = t_all.loc[pk]
        small = row["poss_on"] < config.MIN_POSSESSIONS
        sv = data.player_split_view(f.season, f.bench_cutoff, *pk)
        with col, st.container(border=True):
            st.markdown(f"#### {lab}")
            st.markdown(f"<div class='headline'>{lbv_text(row)}</div><div class='verdict'>{row.get('verdict') or ''}"
                        "</div>", unsafe_allow_html=True)
            st.caption(f"{row['minutes']:,.0f} min in context · {row['bench_pct']:.0%} of games off the bench · "
                       f"{row['MPG']:.1f} MPG")
            st.markdown("<div class='card-h'>Does the team win when he plays?</div>", unsafe_allow_html=True)
            st.markdown(pct_bars(row, ["rapm_net", "rapm_o", "rapm_d", "net_onoff", "share_vs_starters"], peer_pool,
                                 small, noisy), unsafe_allow_html=True)
            st.markdown("<div class='card-h'>Does he hold up when it matters?</div>", unsafe_allow_html=True)
            if not sv.empty:
                st.caption(_split_line(sv, "clutch", "clutch") + "  \n" + _split_line(sv, "leverage", "high"))
            st.markdown("<div class='card-h'>Against good teams and starters?</div>", unsafe_allow_html=True)
            if not sv.empty:
                st.caption(_split_line(sv, "opp_def", "top10") + "  \n" + _split_line(sv, "opp_lineup", "majority"))
            st.markdown("<div class='card-h'>How does he produce?</div>", unsafe_allow_html=True)
            st.markdown(pct_bars(row, ["rts", "usg", "unassisted_share", "ast_pct", "stl_pct"], peer_pool, small, noisy),
                        unsafe_allow_html=True)
            with st.expander("More"):
                st.markdown(pct_bars(row, ["ts", "pts75", "tov_pct", "drb_pct", "blk_pct", "fg3a_rate", "pf75",
                                           "off_onoff", "def_onoff"], peer_pool, small, noisy), unsafe_allow_html=True)
    st.caption("Bars show percentiles (tick = median); hover a row for its definition. Situational numbers are team "
               "net rating with him on, shrunk toward his overall number. LBV and RAPM are season numbers; the rest "
               "follow the sidebar context.")


def tab_situations(f: data.Filters, t_all: pd.DataFrame) -> None:
    st.subheader("Situations")
    st.markdown(f"<div class='filters-line'>{f.season} · each row varies one filter, with the others set to All "
                "(sidebar context filters don't apply here; garbage time excluded except in its own row)</div>",
                unsafe_allow_html=True)
    pk = _pick_player(t_all, f, "situations_player")
    if pk is None:
        return
    sp = data.splits_for_player(f, *pk)
    keys = ["net_on", "net_onoff", "ortg_on", "drtg_on", "ts", "usg", "poss_on"]
    view = sp[["Filter", "Option"] + keys].rename(columns={k: label_of(k) for k in keys})
    small = (sp["poss_on"] < config.MIN_POSSESSIONS).to_numpy()
    styled = view.style.apply(lambda r: [f"color: {MUTED}" if small[r.name] else "" for _ in r], axis=1)
    cfg = {label_of(k): st.column_config.NumberColumn(
        format={"ts": "%.3f", "usg": "%.3f", "poss_on": "%d", "ortg_on": "%.1f", "drtg_on": "%.1f"}.get(k, "%+.1f"),
        help=METRICS[k].definition) for k in keys}
    st.markdown("**Where does he hold up and where doesn't he?** Raw team results with him on, by filter option")
    st.dataframe(styled, column_config=cfg, hide_index=True, use_container_width=True, height=620)
    st.caption(f"Grey rows: fewer than {config.MIN_POSSESSIONS} possessions. Raw numbers: for the shrunk versions "
               "see Player Profile → Pressure moments / Opponents. TS% and usage shown as decimals (0.580 = 58.0%).")


def tab_howto(season: str) -> None:
    st.subheader("How to Read This")
    d = data.load_season(season)
    log = d["log"]
    repl = log["replacement"]["o"] + log["replacement"]["d"]
    brier = WPModel.load().meta["report"]["brier_test"]
    st.markdown(f"""
**The headline: Leverage-Weighted Bench Value (LBV).** Points a player added over a replacement-level player this
season. It multiplies his **lineup-adjusted impact** (RAPM, per 100 possessions, minus replacement level) by his
possessions, **weighting each possession by how much it could swing the game** (leverage). A tied game in the last
minute counts far more than the first quarter; garbage time counts almost nothing. Bench players are judged on the
games they came off the bench. The range is an 80% interval from refitting on 100 resamples of games.

**Lineup-adjusted impact (RAPM).** One regression over every possession separates each player's effect from the
nine others on the floor, so a reserve who mostly faces other benches doesn't get credit for it. Offense and defense
are fit together; λ = {log['overall']['lambda']:,} chosen by cross-validation. Replacement level
({log['replacement_rule']}) is {repl:+.2f} per 100.

**Why raw on/off isn't enough.** Bench players faced 2.3 opposing starters on average in 2023-24 vs. 3.7 for
starters. Raw on/off also turned out to be the **noisiest** number we measured (split-half reliability 0.33, vs.
0.65 for RAPM). It is shown next to RAPM, marked *(noisy)*, with the share of minutes vs. opposing starters.

**Win probability and leverage.** Our own logistic model (lead, time left, possession, home court). On held-out
games it is well calibrated (Brier score {brier:.3f}, vs. 0.25 for a coin flip). Leverage = expected swing in win probability
on a possession, scaled so the average possession = 1. Clutch possessions average 3.6, garbage time 0.1.

**Situational splits** (Pressure moments, Opponents) are team net rating with him on, **shrunk toward his overall
number** by {log['split_prior_poss']:,.0f} possessions (estimated from the data), so 100 clutch possessions can't
produce a headline. The verdict names a situation only if he stands out by 1.5+ per 100 after shrinking.

**Bench-eligible** (per player and team): at least 50% of games off the bench (sidebar slider), 40+ games, 15+
minutes per game. Their numbers use only the games they came off the bench. Everyone else uses all their games.

**Filters.** *Game situation*: clutch (last 5:00 of the 4th/OT within 5), high leverage (top 20%), bench-unit
stretch (first 6:00 of Q2 and Q4), score state mid-game, after an opponent's 8-0 run, home/away, back-to-back.
Garbage time (4th/OT, win probability under 3% or over 97%) is excluded except in "All, including garbage time".
*Opponent lineup / own lineup*: starters on the floor. *Opponent defense*: team defense tier, or the five opponents'
average defensive RAPM in the top/bottom quartile.
""")
    st.image(str(config.FIGURES_DIR / "wp_calibration.png"),
             caption="Win-probability model: calibration on held-out games (left) and win probability by lead and time "
                     "left (right).")
    with st.expander("Which numbers are stable? (split-half reliability)"):
        s = d["stability"].copy()
        s["Metric"] = s["metric"].map(lambda m: METRICS[m].label if m in METRICS else m)
        st.dataframe(s[["Metric", "players", "reliability_full_season", "noisy"]].rename(columns={
            "players": "Players", "reliability_full_season": "Full-season reliability", "noisy": "Noisy"}),
            hide_index=True, use_container_width=True,
            column_config={"Full-season reliability": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Each metric recomputed on odd and even games; the halves' correlation is converted to a full-season "
                   "reliability (Spearman-Brown). Below 0.5 = noisy. Season-to-season version once more seasons load.")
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
        tab_howto(f.season)


main()
