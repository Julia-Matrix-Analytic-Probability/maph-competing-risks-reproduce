# Cause-specific hazards with phase-type shapes: independent latent clocks.
# Cause k has a latent time X_k ~ PH(α_k, T_k); τ = min_k X_k and κ = argmin.
# The likelihood factorizes by cause, so each clock is fitted on its own with the
# censored PH EM: events of cause k are exact, every other record is censored.
# The joint law is a MAPH on the product phase space, with T = T₁ ⊕ T₂ (Kronecker
# sum). We report its log-likelihood, AIC, and CIF distance to Aalen-Johansen.
#
# usage: julia --project=. latent_clocks.jl pbc_cr.csv
include(joinpath(@__DIR__, "common.jl"))

data = ARGS[1]; stem = splitext(data)[1]
events, cens, n = load_cr(data); n == 2 || error("two causes assumed")
recs = records(events, cens); N = length(recs)
ajfile = stem == "pbc_cr" ? "pbc_aj.csv" : "mgus2_aj.csv"
aj, _ = readdlm(joinpath(HERE, ajfile), ',', Any; header = true)
grid = Float64.(aj[:, 1])

"""Fit clock k as a censored PH with m_k phases (dense)."""
function fit_clock(k, mk)
    ev = [(t, 1) for (t, kk) in events if kk == k]
    ce = vcat([t for (t, kk) in events if kk != k], cens)
    s = dense_structure(mk, 1)
    f, ll = fit_structure(s, ev, ce; starts = 20, rng = StableRNG(31k + mk))
    Vector(initial_prob(f)), Matrix(subgenerator(f)), ll
end

kron_sum(A, B) = kron(A, Matrix(I, size(B)...)) + kron(Matrix(I, size(A)...), B)

println("data,m1,m2,phases,npar,loglik,aic,bic,sup_cause1,sup_cause2")
for m1 in 1:3, m2 in 1:4
    α1, T1, _ = fit_clock(1, m1); α2, T2, _ = fit_clock(2, m2)
    α = kron(α1, α2); T = kron_sum(T1, T2)
    t1 = -T1 * ones(m1); t2 = -T2 * ones(m2)
    D = hcat(kron(t1, ones(m2)), kron(ones(m1), t2))
    d = MAPHDist(α ./ sum(α), T, D)
    ll = loglik(d, recs)
    p = sum(mk -> (mk - 1) + mk * (mk - 1) + mk, (m1, m2))
    F = cif(d, grid)
    sup = [maximum(abs.(F[:, k] .- Float64.(aj[:, k+1]))) for k in 1:2]
    @printf("%s,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.3f,%.3f\n", stem, m1, m2, m1 * m2, p, ll,
            aic(ll, p), bic(ll, p, N), sup[1], sup[2])
    flush(stdout)
end
