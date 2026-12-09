# Reproducing "Multi-Absorbing Phase-Type Distributions for Right-Censored Competing Risks Data"

This repository contains the code and data behind every numerical result of the paper

> Zhihao Qiao, Budhi Surya, Azam Asanjarani, and Yoni Nazarathy.
> *Multi-Absorbing Phase-Type Distributions for Right-Censored Competing Risks Data.*
> Submitted, 2026.

Each script below regenerates one table or figure of the paper. Section, table,
and figure numbers refer to the submitted version.

## The paper in brief

In competing risks data, each record gives a time to event and its cause, or a
censoring time if the subject left the study first. The paper models such data
with the *multi-absorbing phase-type* (MAPH) distribution. A continuous-time
Markov chain moves among `m` transient phases and is absorbed into one of `n`
absorbing states. The absorption time is the event time, and the absorbing
state is the cause. A MAPH law is given by an initial distribution `α`, a
sub-generator `T` between phases, and an `m × n` matrix `D` of absorption
rates into each cause.

The paper develops an EM algorithm for MAPH distributions with a general `T`,
for complete and for right-censored records. The M-step is in closed form. The
E-step for a censored record averages over the cause it would have had.

The methods are implemented in two companion Julia packages:

- [PhaseTypeDistributions.jl](https://github.com/Julia-Matrix-Analytic-Probability/PhaseTypeDistributions.jl)
  represents, evaluates, and simulates phase-type and MAPH distributions.
- [PhaseTypeDistributionsFitting.jl](https://github.com/Julia-Matrix-Analytic-Probability/PhaseTypeDistributionsFitting.jl)
  implements the EM fitting and the initialization heuristics.

## The examples

### 1. The running example (Section 2, Figure 2, Appendix D)

A sparse `MAPH_{4,3}` with four phases and three causes (Figure 1 of the paper)
is used throughout. Its three causes can be read as a healthy discharge and two
discharges that need further care.

- `scripts/running_example.jl` computes its sub-distribution functions
  `F(t,k)` and sub-densities `f(t,k)` (Figure 2, written to `sec2data.csv`). It
  also prints the matrices of the worked moment-based initialization in
  Appendix D.

### 2. Recovering a known law (Section 5, "Verification via synthetic data", Tables 2 and 3, Figure 3)

We simulate from the running example and fit a fully connected `MAPH_{4,3}`.
MAPH parameters are not identifiable, so recovery is measured on the law, not
on `(α, T, D)`. The measures are the absorption probabilities, the per-cause
conditional means and squared coefficients of variation, and the integrated
error of the sub-distribution functions.

- `scripts/verify2.jl` fits a single sample of size `L = 5,000` and compares the
  true and fitted `F(t,k)` (Figure 3(a), written to `figdata2.csv`).
- `scripts/verify_scaling.jl` repeats the fit 10 times at each sample size from
  `L = 200` to `L = 20,000` (Table 2 and Figure 3(b), written to
  `verify_scaling.csv`). The errors fall at about the rate `L^(-1/2)`. It takes
  about 85 minutes.
- `scripts/msweep.jl` refits one `L = 5,000` sample at orders `m = 2, ..., 7`,
  from the moment-based and from the simplified initialization (Table 3,
  written to `msweep.csv`). The fit is already close at `m = 2`, and the
  log-likelihood rises at every iteration of every run.

### 3. Intensive-care length of stay (Section 5, "Application to intensive-care length of stay", Tables 4 and 5, Figure 4)

The data are 650 intensive-care stays without pneumonia at admission
(Beyersmann, Allignol, and Schumacher, 2012). There are 589 alive discharges,
55 hospital deaths, and 6 censored stays. Lindqvist (2022) fitted a Coxian
phase-type competing risks model to the same patients.

- `scripts/realdata_censored.jl` fits general and Coxian MAPH models of orders
  `m = 1, ..., 5` to all 650 records with the censored EM (Table 4). It refits
  Lindqvist's model at his own order. This raises the log-likelihood by 21.3
  with the same eight parameters, and more than halves the distance to
  the Aalen-Johansen estimate (Table 5). It writes the coordinates of Figure 4
  to `icu_censored_fig.txt`.
- `scripts/icu_diagnostics.jl` runs two checks quoted in the text. It fits
  single EM runs from the default initialization, to set against the
  multi-start panel. It also starts the EM at Lindqvist's published
  estimates, and shows that the log-likelihood keeps rising from there.

### 4. Heavily censored data and per-cause models (Section 5, "Heavily censored data and per-cause models", Tables 6 and 7, Figure 5)

Two classical datasets from the R package `survival` are heavily censored.
PBC has 418 patients and 55% censoring. MGUS2 has 1,384 patients and 30%
censoring. They show two things.

- **Per-cause models need the joint fit.** A model that gives each cause its
  own phase-type block is itself a MAPH. Under censoring it cannot be fitted
  cause by cause, because a censored record's likelihood involves every cause.
  Fitting each block on its own cause's events, with the censored records
  dropped, distorts the estimates badly. On MGUS2 it costs 259 in log-likelihood and puts
  death by 30 years at 0.88, against the Aalen-Johansen 0.78 (Table 6 and
  Figure 5).
- **Sharing phases between causes.** Six structures are compared by AIC and by
  10-fold cross-validation (Table 7): cause-specific blocks, a shared front
  end, Coxian, acyclic, dense, and independent phase-type clocks (a
  cause-specific hazards model).

All code and results are in `scripts/censored_data/`, which has
[its own README](scripts/censored_data/README.md) with the full tables and the
order to run the scripts.

## Setup

Install Julia 1.12, for example with [juliaup](https://github.com/JuliaLang/juliaup).
Then, from the repository root:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/realdata_censored.jl
```

Every EM run stops when one iteration raises the log-likelihood by less than
`1e-5`, or at the iteration cap set in its script.

To rerun everything in order, with logs in `logs/`:

```sh
./run_all.sh
```

`Project.toml` and `Manifest.toml` pin both packages to the exact commits used
for the paper. All randomness is seeded with StableRNGs, so a rerun gives the
same numbers. Output files are written next to the scripts, and the committed
copies are the outputs used in the paper.

The data export and the diagnostic plots in `scripts/censored_data/` also use R
with the `survival` package, and Python 3.

## Data

- `scripts/sir_adm.csv`: the intensive-care data `sir.adm` from the R package
  `mvna`.
- `scripts/censored_data/pbc_cr.csv` and `mgus2_cr.csv`: the `pbc` and `mgus2`
  data from the R package `survival`, exported by `prepare_data.R` as
  `time,cause` with time in years and cause 0 for a censored record. The files
  `pbc_aj.csv` and `mgus2_aj.csv` hold the Aalen-Johansen cumulative incidence.

## Licence

The code is released under the MIT licence. The datasets remain under the
terms of the R packages they come from.
