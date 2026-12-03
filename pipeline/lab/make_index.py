"""Validate idea JSONs and write ideas_index.json."""
import json, glob, os
W = os.path.join(os.environ.get("BENCH_WORK", "."), "lab")
REQ = ["id", "title", "perspective", "audience_question", "one_sentence", "label", "why_label", "chart", "data", "caveats"]
TYPES = {"scatter", "line", "bar", "stacked_bar", "heatmap", "strip", "table", "dot_range", "small_multiples", "lollipop"}
idx = []
for f in sorted(glob.glob(f"{W}/ideas/*.json")):
    d = json.load(open(f))
    miss = [k for k in REQ if k not in d]
    assert not miss, (f, miss)
    assert d["label"] in ("holds up", "descriptive", "don't use"), f
    assert d["perspective"] in ("coach", "gm", "exec", "game", "role"), f
    assert d["chart"]["type"] in TYPES, (f, d["chart"]["type"])
    assert len(d["title"].split()) <= 8, (f, d["title"])
    for bad in ("leverage", "stakes"):
        assert bad not in json.dumps(d).lower(), (f, bad)
    idx.append({"id": d["id"], "file": "ideas/" + os.path.basename(f), "title": d["title"], "perspective": d["perspective"], "label": d["label"],
                "one_sentence": d["one_sentence"], "kb": round(os.path.getsize(f) / 1024)})
top5 = [
    {"id": "19_points_added_per_game", "why": "Turns the per-100 rating into points per game at his actual minutes, so GMs compare an 8-minute specialist with a 25-minute backup; repeats r=0.80; one lollipop per season."},
    {"id": "22_portability", "why": "Answers the promote-or-acquire question with an out-of-sample rule: ratings hold on promotion, team changers come in ~0.8/100 below; tiny chart, big decision."},
    {"id": "35_player_compare", "why": "Side-by-side card of 2-3 bench options with percentiles; every row is a stable stat, so it gives coaches the 'how he plays' context the rating lacks."},
    {"id": "01_rotation_clock", "why": "The coach's view the explorer lacks: when each bench player is actually on the floor (deployment habit repeats r=0.38-0.49); instantly readable heat strip."},
    {"id": "13_team_late_trust", "why": "Team habit that repeats (r=0.61) and pairs naturally with the existing Teams starters-vs-bench view; shows which coaches close games with their bench."},
]
ids = {i["id"] for i in idx}
assert all(t["id"] in ids for t in top5)
from collections import Counter
summary = {"by_label": Counter(i["label"] for i in idx), "by_perspective": Counter(i["perspective"] for i in idx), "total_kb": sum(i["kb"] for i in idx)}
json.dump({"ideas": idx, "top5": top5, "summary": summary,
           "notes_for_designer": [
               "Every file's data is either {cols, rows} (rows = arrays in cols order) or a dict of such tables; 30_game_story_line.data is a list of games each with points{cols,rows}.",
               "Season selector needed: 01,02,03,05,06,07,08,09,11(team),12,13,14,19,20,21,29,30,31-35; team selector: 01,03,05,08,09,21,31-34; player selector: 16 (overlay), 18, 35 (2-3 players), 36 (last 3 seasons only).",
               "Bench = not in that game's first five; all regular season except 23 and 27 (playoffs). Score states use the state when a stint starts.",
               "Impact/rating = the dashboard's recent-level rating (points per 100 possessions vs an average player); 'adjusted' margins subtract what the 10 players' prior-season ratings predict.",
               "2025-26 role stats parse a different description format (handled); shot distance in 2025-26 is decimal feet.",
               "Ideas labelled \"don't use\" (04,07,17,24-28) carry evidence only; show them, if at all, as 'tested and rejected' cards."]},
          open(f"{W}/ideas_index.json", "w"), indent=1)
print(json.dumps(summary, default=dict)); print(len(idx))
