"""Repair rows where an unquoted comma in the last column (description) split it into extra fields."""
import csv, sys, os, glob
src, dst = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(os.path.join(src, "20*_combined_stats.csv"))):
    if int(os.path.basename(f)[:4]) < 2014: continue
    with open(f, newline="", encoding="utf-8") as fi, open(os.path.join(dst, os.path.basename(f)), "w", newline="", encoding="utf-8") as fo:
        r = csv.reader(fi); w = csv.writer(fo); h = next(r); w.writerow(h); fixed = bad = 0
        for row in r:
            if len(row) > len(h) and h[-1] == "description":
                row = row[:len(h)-1] + [",".join(row[len(h)-1:])]; fixed += 1
            if len(row) != len(h): bad += 1; continue
            w.writerow(row)
    print(os.path.basename(f), "fixed", fixed, "dropped", bad, flush=True)
