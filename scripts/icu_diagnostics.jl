# Two intensive-care diagnostics quoted in the paper (Section 5.2 and the conclusion):
# (1) a single EM run from the default simplified initialization, at m = 2..4, to set
#     against the multi-start panel of realdata_censored.jl;
# (2) the EM started at Lindqvist's (2022) published estimates, showing that the
#     published point is not a stationary point of our likelihood.
# Same data, likelihood, and stopping rule (tol = 1e-5) as realdata_censored.jl.
using PhaseTypeDistributionsFitting, PhaseTypeDistributions
using Distributions, Statistics, LinearAlgebra, Printf, Random
const PTDF = PhaseTypeDistributionsFitting

include(joinpath(@__DIR__, "aj_helpers.jl"))

# ---- data ----------------------------------------------------------------
hdr, rows = readcsv(joinpath(@__DIR__, "sir_adm.csv"))
pneu = parse.(Int, col(hdr, rows, "pneu"))
stat = parse.(Int, col(hdr, rows, "status"))   # 0 censored, 1 discharge, 2 death
time = parse.(Float64, col(hdr, rows, "time"))

keep = findall(==(0), pneu)
events = [(time[i], stat[i]) for i in keep if stat[i] != 0]
cens = [time[i] for i in keep if stat[i] == 0]
allobs = vcat(events, [(c, 0) for c in cens])          # cause 0 = censored
L, n = length(keep), 2

@printf("ICU (sir.adm, pneu==0): %d patients = %d discharge + %d death + %d censored\n",
        L, count(e -> e[2] == 1, events), count(e -> e[2] == 2, events), length(cens))
@printf("  censoring times: %s\n", string(sort(cens)))

# ---- likelihood on all 650 records, day scale ----------------------------
surv(d, u) = only(Vector(initial_prob(d))' * exp(Matrix(subgenerator(d)) * u) *
                  ones(nphases(d)))
loglik(d) = sum(log(max(pdf(d, t, k), 1e-300)) for (t, k) in events) +
            sum(log(max(surv(d, c), 1e-300)) for c in cens; init = 0.0)



# ---- Lindqvist's published estimates, reconstructed ----------------------
# Example 6 reports the canonical mixture weights p_ij (subchain i, risk j) and
# the phase rates λ. In that canonical form the ith subchain enters in state
# m-i+1 and runs through phases m-i+1..m, so it is a generalized Erlang with
# rates λ_{m-i+1},...,λ_m and risk j is then certain. Encode the mixture as a
# MAPH with one block per (i, j) with p_ij > 0.
function mixture_maph(comps)
    ms = [length(c.rs) for c in comps]
    m = sum(ms); off = [0; cumsum(ms)]
    α = zeros(m); T = zeros(m, m); D = zeros(m, n)
    for (b, c) in enumerate(comps)
        r = (off[b] + 1):off[b + 1]
        α[r[1]] = c.w
        for (q, ρ) in enumerate(c.rs)
            T[r[q], r[q]] = -ρ
            q < length(c.rs) ? (T[r[q], r[q + 1]] = ρ) : (D[r[q], c.j] = ρ)
        end
    end
    return MAPHDist(α, T, D)
end

mL = 3
λL = [1.5147, 0.6938, 0.0946]
PL = [0.0 0.0; 0.0410 0.0; 0.8712 0.0878]        # PL[i, j] = p_ij
lind = mixture_maph([(w = PL[i, j], rs = λL[(mL - i + 1):mL], j = j)
                     for i in 1:mL, j in 1:n if PL[i, j] > 0])

println("\n== Single start (default simplified init), censored EM ==")
for m in 2:4
    d0 = PTDF.maph_simplified_init(m, events; censored = cens)
    f  = fit_mle(MAPHDist, events; init = d0, censored = cens, maxiter = 3000, tol = 1e-5)
    @printf("  m=%d  single-start loglik = %.2f\n", m, loglik(f))
end

println("\n== EM started at Lindqvist's published estimates ==")
@printf("  published loglik           = %.2f\n", loglik(lind))
fL = fit_mle(MAPHDist, events; init = lind, censored = cens, maxiter = 3000, tol = 1e-5)
@printf("  EM started there climbs to = %.2f\n", loglik(fL))
