import json, os, sys, math, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analyst"))
from common import W, H, A, SEASONS, RSD, UNRATED, prior_ratings, load, yoy  # noqa
OUT = f"{W}/lab/ideas"; CACHE = f"{W}/lab/cache"
os.makedirs(OUT, exist_ok=True)


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (o is None or (isinstance(o, float) and math.isnan(o)) or np.isnan(o)) else float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


def write_idea(nn, slug, **kw):
    kw = {"id": f"{nn:02d}_{slug}", **kw}
    path = f"{OUT}/{nn:02d}_{slug}.json"
    s = json.dumps(clean(kw), separators=(",", ":"), allow_nan=False)
    open(path, "w").write(s)
    kb = len(s) / 1024
    print(f"{path} {kb:.0f} KB {'<<< TOO BIG' if kb > 250 else ''}", flush=True)
    return path


def rows(df, cols=None, nd=2):
    df = df[cols] if cols else df
    out = []
    for r in df.itertuples(index=False):
        out.append([round(float(v), nd) if isinstance(v, (float, np.floating)) and not pd.isna(v) else (None if isinstance(v, float) and pd.isna(v) else v) for v in r])
    return {"cols": list(df.columns), "rows": out}


def r_(x, n=2):
    return None if x is None or pd.isna(x) else round(float(x), n)
