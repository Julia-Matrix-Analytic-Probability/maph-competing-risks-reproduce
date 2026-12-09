# Heavily censored data and per-cause models (Section 5)

These scripts produce every number, table, and figure of the subsection
"Heavily censored data and per-cause models" (`sec:censored-data`) of the
paper. All randomness is seeded with StableRNGs.

## Question

1. Under right censoring, can a per-cause model be fitted cause by cause?
   A censored record contributes `sum_k pi_k S_k(c)` to the likelihood, so a
   mixture of per-cause phase-type laws (a block-diagonal MAPH) must be fitted
   jointly. We compare the joint censored-EM fit with the shortcut that fits
   each cause on its own events, drops the censored records, and weights the
   causes by their observed shares.
2. Does sharing phases between causes help? We compare six structures, all
   fitted by the censored EM.

## Data

Both datasets come with the R package `survival`. `prepare_data.R` writes them
as `time,cause` CSVs (time in years, cause 0 = censored), together with the
Aalen-Johansen cumulative incidence on a grid (`*_aj.csv`).

| data | records | cause 1 (rare) | cause 2 | censored |
|---|---|---|---|---|
| PBC (`pbc_cr.csv`) | 418 | 25 transplants | 161 deaths | 232 (55%) |
| MGUS2 (`mgus2_cr.csv`) | 1,384 | 115 PCM | 860 deaths | 409 (30%) |

## Structures

The code names differ from the paper's names in one place.

| code name | paper name | description |
|---|---|---|
| `separate` | cause-specific blocks | block-diagonal `T`, each block absorbs into one cause; every split of `m` between the causes |
| `frontend` | shared front end | one shared phase that can absorb into either cause or enter one block per cause |
| `coxian` | Coxian | the Coxian structure of Lindqvist (2022) |
| `acyclic` | acyclic | upper-triangular `T` |
| `dense` | dense | general `T` |
| `latent_clocks.jl` | independent clocks | cause-specific hazards: an independent PH clock per cause; a MAPH on the product space with `T = T1 ⊕ T2`. Its likelihood factorizes, so each clock is fitted alone by the censored PH EM, with the other cause's events treated as censored |

Orders `m = 3..6` for the first five structures. Each fit is the best of 20
random starts (150 iterations each, the best 3 run to at most 3,000
iterations), followed by warm starts from the fits nested in it (`refine.jl`), so a
larger model is never fitted worse than a model it contains. Clocks: up to 3
phases for the rare cause and 4 for the common cause, 20 starts each.

## Results

**Joint fit vs. the cause-by-cause shortcut** (same block model; paper Table 6
and Figure 5; `naive_*.csv`, `fig_mgus2_cr.tex`). Sup distances to
Aalen-Johansen are for rare / common cause.

| data | fit | log-lik | sup distance |
|---|---|---|---|
| PBC | shortcut (censored dropped) | -894.17 | 0.057 / 0.365 |
| PBC | joint censored EM | -713.64 | 0.011 / 0.062 |
| MGUS2 | shortcut (censored dropped) | -3887.83 | 0.045 / 0.198 |
| MGUS2 | joint censored EM | -3629.05 | 0.030 / 0.031 |

**AIC-best order per structure** (paper Table 7; `table_*.csv`,
`latent_clocks_*.csv`).

| data | structure | m | split | #par | log-lik | AIC |
|---|---|---|---|---|---|---|
| PBC | cause-specific blocks | 3 | 2+1 | 7 | -713.64 | 1441.3 |
| PBC | shared front end | 3 | 1+1 | 8 | -713.32 | 1442.6 |
| PBC | Coxian | 3 | | 8 | -713.06 | 1442.1 |
| PBC | acyclic | 3 | | 11 | -713.06 | 1448.1 |
| PBC | dense | 3 | | 14 | -713.06 | 1454.1 |
| PBC | independent clocks | 2 | 2x1 | 6 | -714.32 | **1440.6** |
| MGUS2 | cause-specific blocks | 4 | 1+3 | 13 | -3629.05 | 7284.1 |
| MGUS2 | shared front end | 4 | 1+2 | 13 | -3628.97 | 7283.9 |
| MGUS2 | Coxian | 4 | | 11 | -3628.65 | **7279.3** |
| MGUS2 | acyclic | 3 | | 11 | -3632.86 | 7287.7 |
| MGUS2 | dense | 3 | | 14 | -3632.86 | 7293.7 |
| MGUS2 | independent clocks | 2 | 1x2 | 6 | -3638.08 | 7288.2 |

**10-fold cross-validation** (`cv_*_fold*.csv`, summarised by `cv_summary.py`).
Folds are stratified by outcome; splits are chosen on the training folds;
censored held-out records are scored by `log S(c)`. Acyclic was not
cross-validated. The independent clocks are cross-validated on the same folds
by `cv_clocks.jl` (`cv_clocks_*_fold*.csv`).

- PBC: the other structures, at all orders, within 2.5 of each other in held-out log-likelihood (fold SE about 1).
- MGUS2: cause-specific blocks (m = 4) best; shared front end 1.7 behind
  (SE 0.7); Coxian 4.5 behind (SE 1.6).
- Independent clocks: on MGUS2 the 2x4 pair (24 parameters) is level with
  cause-specific blocks (0.1 behind, SE 2.1), and the AIC-best 1x2 pair is 5.5
  behind (SE 4.9). On PBC the best pair (2x1) is 1.1 behind (SE 1.9).

**Reading.** The censoring result is strong on both datasets. Sharing phases
gives no consistent gain: on MGUS2 the AIC prefers the shared Coxian but CV
prefers cause-specific blocks, and PBC is a tie. The independent clocks, the
one structure that can be fitted cause by cause, are worse by AIC on MGUS2 and
need 24 parameters to match the 13-parameter cause-specific blocks in CV.

## Running

From this directory (the Julia environment is the one at the repository root):

```sh
Rscript prepare_data.R                              # data and Aalen-Johansen grids
julia --project=../.. fit_full.jl pbc_cr.csv separate 4 # one (data, structure, m); repeat over all
julia --project=../.. refine.jl pbc_cr.csv              # warm-start refinement (also mgus2_cr.csv)
julia --project=../.. summarize.jl                      # table_*.csv and cif_*.csv
julia --project=../.. naive.jl mgus2_cr.csv             # shortcut vs joint (also pbc_cr.csv)
python3 make_tex_figure.py mgus2_cr 0.5             # pgfplots coordinates for Figure 5
julia --project=../.. latent_clocks.jl pbc_cr.csv       # independent clocks (also mgus2_cr.csv)
julia --project=../.. cv.jl pbc_cr.csv 3 [maxorder]     # one CV fold; run folds 1..10 per dataset
julia --project=../.. cv_clocks.jl pbc_cr.csv           # CV of the clocks, all folds (also mgus2_cr.csv)
python3 cv_summary.py pbc_cr                        # CV totals and SEs
Rscript plot_cif.R                                  # diagnostic CIF plots (not in the paper)
```

`cv.jl` writes a `.lock` per fold so several queues can share the folds.
Delete the lock files before a fresh CV run. The serialized fits (`full_*.jls`)
that `naive.jl` reads are produced by `fit_full.jl` and `refine.jl` and are not
committed.
