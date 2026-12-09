#!/usr/bin/env bash
# Rerun every numerical result of the paper, in dependency order.
# Logs go to logs/. Independent jobs run in parallel, JOBS at a time
# (default 4), next to the six jobs of Sections 2 to 5.2.
# Usage: ./run_all.sh  or  JOBS=6 ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
JOBS=${JOBS:-4}
ROOT=$(pwd)
mkdir -p logs
J="julia --project=$ROOT"
export J ROOT
julia --project=. -e 'using Pkg; Pkg.instantiate()'

echo "== Section 2 and Section 5.1: running example and synthetic data"
(cd scripts && $J running_example.jl > ../logs/running_example.log 2>&1) &
(cd scripts && $J verify2.jl         > ../logs/verify2.log 2>&1) &
(cd scripts && $J msweep.jl          > ../logs/msweep.log 2>&1) &
(cd scripts && $J verify_scaling.jl  > ../logs/verify_scaling.log 2>&1) &

echo "== Section 5.2: intensive-care data"
(cd scripts && $J realdata_censored.jl > ../logs/realdata_censored.log 2>&1) &
(cd scripts && $J icu_diagnostics.jl   > ../logs/icu_diagnostics.log 2>&1) &

echo "== Section 5.3: PBC and MGUS2"
cd scripts/censored_data
rm -f results/cv_*.lock
# Full-data fits: every (data, structure, order).
for d in pbc_cr.csv mgus2_cr.csv; do
  for s in separate frontend coxian acyclic dense; do
    for m in 3 4 5 6; do echo "$d $s $m"; done
  done
done | xargs -P "$JOBS" -n 3 sh -c '$J fit_full.jl "$0" "$1" "$2" > "$ROOT/logs/fit_full_${0%.csv}_$1_$2.log" 2>&1'
$J refine.jl pbc_cr.csv   > "$ROOT/logs/refine_pbc_cr.log" 2>&1 & r1=$!
$J refine.jl mgus2_cr.csv > "$ROOT/logs/refine_mgus2_cr.log" 2>&1 & r2=$!
wait $r1 $r2
$J summarize.jl > "$ROOT/logs/summarize.log" 2>&1
for d in pbc_cr.csv mgus2_cr.csv; do $J naive.jl $d > "$ROOT/logs/naive_${d%.csv}.log" 2>&1; done
python3 make_tex_figure.py mgus2_cr 0.5 > "$ROOT/logs/make_tex_figure.log" 2>&1
for d in pbc_cr mgus2_cr; do $J latent_clocks.jl $d.csv > results/latent_clocks_$d.csv 2> "$ROOT/logs/latent_clocks_$d.log"; done
# Cross-validation: PBC to order 6, MGUS2 to order 5, as in the paper.
{ for f in $(seq 1 10); do echo "pbc_cr.csv $f 6"; echo "mgus2_cr.csv $f 5"; done; } \
  | xargs -P "$JOBS" -n 3 sh -c '$J cv.jl "$0" "$1" "$2" > "$ROOT/logs/cv_${0%.csv}_fold$1.log" 2>&1'
$J cv_clocks.jl pbc_cr.csv   > "$ROOT/logs/cv_clocks_pbc_cr.log" 2>&1 & c1=$!
$J cv_clocks.jl mgus2_cr.csv > "$ROOT/logs/cv_clocks_mgus2_cr.log" 2>&1 & c2=$!
wait $c1 $c2
for d in pbc_cr mgus2_cr; do python3 cv_summary.py $d > "$ROOT/logs/cv_summary_$d.txt"; done
cd "$ROOT"
wait
echo "done; see logs/"
