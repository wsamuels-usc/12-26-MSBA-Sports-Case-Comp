"""Bench Explorer — Streamlit app.

Serves the Bench Explorer dashboard (Leverage-Weighted Bench Value for NBA bench players, 2014-15 to 2025-26)
inside Streamlit. The dashboard is one HTML page that loads six JSON data files; here they are embedded into the
page so it runs inside Streamlit's component frame with no extra server.
Team: LBV metric by Will, Coach tab logic adapted from Eric's Sub Advisor, dashboard by Andy.
Run locally:  pip install -r requirements.txt && streamlit run streamlit_app.py
"""
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).parent
DATA_FILES = ["lbv.json", "playoffs.json", "situ.json", "coach_lbv.json", "tags.json", "compare.json"]

st.set_page_config(page_title="Bench Explorer", page_icon="🏀", layout="wide")
# trim Streamlit's own padding and chrome so the dashboard fills the page
st.markdown("""<style>
.block-container{padding:0 .5rem 0 .5rem;max-width:100%}
header[data-testid="stHeader"]{display:none}
#MainMenu, footer{visibility:hidden}
iframe{border:0}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading Bench Explorer…")
def build_page() -> str:
    """Return the dashboard HTML with every data file embedded and fetch() answered from memory."""
    html = (HERE / "index.html").read_text(encoding="utf-8")
    data = {name: json.loads((HERE / name).read_text(encoding="utf-8")) for name in DATA_FILES}
    shim = (
        "<script>window.__BENCH_DATA = " + json.dumps(data, separators=(",", ":")).replace("</", "<\\/") + ";"
        "(function(){const real = window.fetch ? window.fetch.bind(window) : null;"
        "window.fetch = function(url, opts){const name = String(url).split('/').pop().split('?')[0];"
        "if (Object.prototype.hasOwnProperty.call(window.__BENCH_DATA, name))"
        "  return Promise.resolve(new Response(JSON.stringify(window.__BENCH_DATA[name]), {status: 200, headers: {'Content-Type': 'application/json'}}));"
        "return real ? real(url, opts) : Promise.reject(new Error('fetch unavailable'));};})();</script>"
    )
    return html.replace("<script>", shim + "<script>", 1)


components.html(build_page(), height=2600, scrolling=True)
