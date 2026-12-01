"""Sum held-out log-likelihoods over folds, per (model, m); with fold-level SE of differences vs separate."""
import csv, sys, glob, math, collections
stem = sys.argv[1]
files = glob.glob(f"results/cv_{stem}_fold*.csv") + glob.glob(f"results/cv_clocks_{stem}_fold*.csv")
rows = [r for f in files for r in csv.DictReader(open(f))]
folds = sorted({int(r["fold"]) for r in rows})
by = collections.defaultdict(dict)
for r in rows: by[(r["model"], int(r["m"]))][int(r["fold"])] = (float(r["test_loglik"]), int(r["npar"]), r["split"])
print(f"{stem}: {len(folds)} folds")
best_sep = max((k for k in by if k[0] == "separate"), key=lambda k: sum(v[0] for v in by[k].values()))
for k in sorted(by, key=lambda k: -sum(v[0] for v in by[k].values())):
    v = by[k]; tot = sum(x[0] for x in v.values())
    d = [v[f][0] - by[best_sep][f][0] for f in folds if f in v and f in by[best_sep]]
    se = math.sqrt(len(d)) * (sum((x - sum(d)/len(d))**2 for x in d) / (len(d)-1))**0.5 if len(d) > 1 else float("nan")
    print(f"{k[0]:10s} m={k[1]}  npar~{v[folds[0]][1]:2d}  heldout={tot:9.2f}  vs best separate ({best_sep[0]} m={best_sep[1]}): {sum(d):+6.2f} (se {se:.2f})  wins {sum(x>0 for x in d)}/{len(d)}")
