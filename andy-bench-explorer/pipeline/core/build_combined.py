"""Build one SQLite database of NBA play-by-play for 2014-15 through 2025-26.
Usage: python3 build_combined.py <csv_folder> <out.db>
- Table `pbp`: every column from the older 44-column files plus the extra 2025-26 columns (NULL for older seasons).
- Added: `season` ('2014-15' ...), `season_type` ('Regular Season' | 'IST Final' | 'Play-In' | 'Playoffs'), `player_id` (2025-26 only).
  In-Season Tournament group/knockout games count as Regular Season; the IST final (game_id 006...) does not.
- Cleaning: game_id zero-padded to 10 chars; M/D/YYYY dates -> YYYY-MM-DD; 2025-26 "ID/Name" players split into player_id + player;
  the text "None" in numeric columns -> NULL.
"""
import csv, sqlite3, sys, os, glob, time
from datetime import datetime
src, dst = sys.argv[1], sys.argv[2]
INT = {"period","away_score","home_score","play_id","num","outof","points"}
REAL = {"shot_distance","original_x","original_y","converted_x","converted_y"}
OLD = None; EXTRA = ["away_team","home_team","team_possession","time_actual","qualifiers1","qualifiers2","qualifiers3","qualifiers4","area","area_detail","official"]
def stype(ds, gid):
    if "Playoffs" in ds: return "Playoffs"
    if "Play-in" in ds or "Play-In" in ds: return "Play-In"
    if gid.startswith("006"): return "IST Final"
    if gid.startswith("005"): return "Play-In"
    return "Regular Season"
def fdate(v): return v if "-" in v else datetime.strptime(v, "%m/%d/%Y").strftime("%Y-%m-%d")
if os.path.exists(dst): os.remove(dst)
con = sqlite3.connect(dst); con.execute("PRAGMA journal_mode=OFF"); con.execute("PRAGMA synchronous=OFF")
files = sorted(glob.glob(os.path.join(src, "20*_combined_stats.csv")))
files = [f for f in files if int(os.path.basename(f)[:4]) >= 2014]
for f in files:
    t0 = time.time(); y = int(os.path.basename(f)[:4]); season = f"{y}-{str(y+1)[2:]}"
    with open(f, newline="", encoding="utf-8") as fh:
        r = csv.reader(fh); hdr = next(r)
        if OLD is None:
            OLD = [c for c in hdr if c not in EXTRA] if "converted_x" in hdr else None
            cols = ["season","season_type"] + OLD + EXTRA + ["player_id"]
            typ = lambda c: "INTEGER" if c in INT else "REAL" if c in REAL else "TEXT"
            con.execute("CREATE TABLE pbp (\n  " + ",\n  ".join(f'"{c}" {typ(c)}' for c in cols) + "\n)")
            ins = f"INSERT INTO pbp VALUES ({','.join('?'*len(cols))})"
        pos = {c: i for i, c in enumerate(hdr)}
        batch, n = [], 0
        for row in r:
            if len(row) != len(hdr): raise ValueError(f"{f}: bad row length")
            out = []
            gid = row[pos["game_id"]]; gid = gid.zfill(10) if gid.isdigit() else gid
            pid = None
            for c in OLD + EXTRA:
                v = row[pos[c]] if c in pos else ""
                if c == "game_id": v = gid
                elif c == "date" and v: v = fdate(v)
                elif c == "player" and "/" in v and v.split("/", 1)[0].isdigit(): pid, v = v.split("/", 1)
                if v == "" or (v == "None" and (c in INT or c in REAL)): out.append(None)
                elif c in INT: out.append(int(float(v)))
                elif c in REAL: out.append(float(v))
                else: out.append(v)
            batch.append([season, stype(row[pos["data_set"]], gid)] + out + [pid])
            if len(batch) == 100000: con.executemany(ins, batch); n += len(batch); batch = []
        con.executemany(ins, batch); n += len(batch)
    con.commit(); print(f"{season}: {n:,} rows in {time.time()-t0:.0f}s", flush=True)
for name, expr in [("season","season, season_type"), ("game_id","game_id"), ("player","player"), ("event_type","event_type"), ("team","team"), ("game_period","game_id, period")]:
    t0 = time.time(); con.execute(f"CREATE INDEX idx_pbp_{name} ON pbp({expr})"); con.commit(); print(f"index {name} {time.time()-t0:.0f}s", flush=True)
con.close(); print("size MB", os.path.getsize(dst) // 1e6)
