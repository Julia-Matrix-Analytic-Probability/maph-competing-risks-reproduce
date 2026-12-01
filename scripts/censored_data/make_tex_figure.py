"""Write pgfplots coordinates for the MGUS2 CIF figure of the paper.

Reads results/naive_<stem>.csv and <stem>'s Aalen-Johansen grid. Writes
results/fig_<stem>.tex with one \\addplot per curve and cause, thinned to a
step of `step` years so the TeX stays small.

usage: python3 make_tex_figure.py mgus2_cr 0.5
"""
import csv, sys, os

stem = sys.argv[1]; step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
here = os.path.dirname(os.path.abspath(__file__))
ajfile = {"pbc_cr": "pbc_aj.csv", "mgus2_cr": "mgus2_aj.csv"}[stem]

def thin(rows):
    out, nxt = [], 0.0
    for r in rows:
        if r[0] >= nxt - 1e-9:
            out.append(r); nxt = r[0] + step
    return out

aj = [(float(r["time"]), float(r["cif1"]), float(r["cif2"]))
      for r in csv.DictReader(open(os.path.join(here, ajfile)))]
fits = {}
for r in csv.DictReader(open(os.path.join(here, "results", f"naive_{stem}.csv"))):
    fits.setdefault(r["fit"], []).append((float(r["time"]), float(r["cif1"]), float(r["cif2"])))

style = {"aj": "empcol, thick, const plot",
         "best_shared": "ourcol, thick",
         "joint_separate": "sepcol, thick, dashed",
         "naive": "naivecol, thick, dotted"}
lines = []
for k in (1, 2):
    lines.append(f"% ---- cause {k}")
    for name, rows in [("aj", aj)] + [(n, fits[n]) for n in ("best_shared", "joint_separate", "naive")]:
        pts = "".join(f"({t:.2f},{max(0.0, (c1 if k == 1 else c2)):.4f})" for t, c1, c2 in thin(rows))
        lines.append(f"\\addplot[{style[name]}] coordinates {{{pts}}};  % {name}")
open(os.path.join(here, "results", f"fig_{stem}.tex"), "w").write("\n".join(lines) + "\n")
print("wrote", os.path.join("results", f"fig_{stem}.tex"))
