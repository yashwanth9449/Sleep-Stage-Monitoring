"""Score unseen recordings and print a results table.
Usage: python tests/run_unseen.py FILE1.edf FILE2.edf FILE3.edf [--channel "C3-A2"]"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inference import SleepScorer, InvalidInput

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--channel", default=None)
args = ap.parse_args()
scorer = SleepScorer()
rows = []
for p in args.files:
    try:
        r = scorer.score_file(p, channel=args.channel)
    except InvalidInput as e:
        print(f"{os.path.basename(p)}: REJECTED - {e}"); continue
    pct = {s["stage"]: s["percent"] for s in r["summary"]}
    rows.append(dict(file=os.path.basename(p), channel=r["channel"], epochs=r["n_epochs"], hours=r["hours"],
                     **{f"%{k}": v for k, v in pct.items()}, mean_conf=r["mean_confidence"],
                     seconds=r["timing"]["total_s"], notes="; ".join(r["warnings"])))
if rows:
    keys = list(rows[0]); print(" | ".join(keys))
    for r in rows: print(" | ".join(str(r[k]) for k in keys))
    with open(os.path.join("tests", "unseen_results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("\nSaved tests/unseen_results.csv")
