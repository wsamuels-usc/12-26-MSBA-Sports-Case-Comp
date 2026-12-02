"""Smoke tests: the dashboard renders every tab without errors, with default and non-default filters.

Needs the processed tables (``python -m src.pipeline``). Uses Streamlit's built-in AppTest (no browser).
"""
from streamlit.testing.v1 import AppTest

APP = "app/app.py"


def _run(at: AppTest) -> AppTest:
    at.run(timeout=120)
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_default_view_renders():
    at = _run(AppTest.from_file(APP))
    assert len(at.tabs) >= 5
    assert any("Leverage-Weighted Bench Value" in s.value for s in at.subheader)


def test_filters_and_roles_render():
    at = _run(AppTest.from_file(APP))
    at.sidebar.radio[0].set_value("Starters")
    for sb in at.sidebar.selectbox:
        if sb.label == "Opponent lineup":
            sb.set_value("Majority starters (3-5 on the floor)")
        if sb.label == "Own lineup":
            sb.set_value("All-bench lineup")
        if sb.label == "Game situation":
            sb.set_value("Clutch: trailing")
        if sb.label == "Opponent defense":
            sb.set_value("Strong defenders on the floor")
    _run(at)
    at.sidebar.radio[0].set_value("All players")
    _run(at)


def test_compare_two_players():
    at = _run(AppTest.from_file(APP))
    ms = at.multiselect[0]
    ms.set_value(ms.options[:2])
    _run(at)
