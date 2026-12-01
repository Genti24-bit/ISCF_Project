"""Compare conditions over seeds.  Usage: python compare_runs.py results.csv [--baseline A] [--boot 10000]
CSV columns: condition,task,seed,accuracy   (accuracy in %). Needs only numpy."""
import argparse, csv, collections
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--baseline", default="A"); ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
R = collections.defaultdict(dict)                      # (condition, task) -> {seed: acc}
for r in csv.DictReader(open(a.csv)):
    R[(r["condition"], r["task"])][r["seed"]] = float(r["accuracy"])
conds = sorted({c for c, _ in R}); tasks = sorted({t for _, t in R}, key=lambda x: (len(x), x))
rng = np.random.default_rng(0)
print(f"{'task':>6} {'cond':>5} {'n':>3} {'mean':>7} {'sd':>6} | vs {a.baseline}: {'diff':>7} {'95% CI over seeds':>20} {'better':>7}")
for t in tasks:
    base = R.get((a.baseline, t), {})
    for c in conds:
        d = R.get((c, t))
        if not d: continue
        v = np.array(list(d.values()))
        line = f"{t:>6} {c:>5} {len(v):>3} {v.mean():7.2f} {v.std(ddof=1) if len(v)>1 else 0:6.2f} |"
        if c != a.baseline and base:
            seeds = sorted(set(d) & set(base))
            if seeds:
                x = np.array([d[s] - base[s] for s in seeds])
                bs = rng.choice(x, (a.boot, len(x))).mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                line += f"        {x.mean():+7.2f} [{lo:+6.2f}, {hi:+6.2f}]   {int((x>0).sum())}/{len(x)}"
        print(line)
