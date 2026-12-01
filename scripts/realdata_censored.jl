# Right-censored re-analysis of the ICU length-of-stay data (sir.adm), and the
# head-to-head comparison with Lindqvist (2022, Example 6), who analysed the
# same 650 patients with a Coxian competing-risks model.
#
# Everything is on the ORIGINAL day scale, so the log-likelihoods are directly
# comparable with a model fitted outside this package. (The earlier exact-event
# analysis in realdata.jl normalized time by the sample mean; that shifts every
# log-likelihood by the constant L·log(s) and leaves AIC/BIC differences
# unchanged.)
#
# Generates the revised Table 4 (order selection on all 650 records), the
# Lindqvist comparison table, and icu_censored_fig.txt with figure coordinates.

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

ugrid = collect(range(0.0, 80.0; length = 401))
aj = aalen_johansen(allobs, n, ugrid)
supdist(d) = [maximum(abs.([cdf(d, u, k) for u in ugrid] .- aj[:, k])) for k in 1:n]
println("\nAalen-Johansen CIF at u = 80: ", round.(aj[end, :]; digits = 4))

# How much does the choice of nonparametric reference matter? The naive
# empirical sub-distribution ignores the censoring mechanism entirely; with 6 of
# 650 records censored it should be close to Aalen-Johansen, and the gap is
# worth quoting so the goodness-of-fit numbers are not read as reference-specific.
emp = [count(e -> e[1] <= u && e[2] == k, allobs) / L for u in ugrid, k in 1:n]
println("  sup|empirical - Aalen-Johansen| per cause: ",
        round.([maximum(abs.(emp[:, k] .- aj[:, k])) for k in 1:n]; digits = 5))

# Free parameters: general MAPH_{m,n} has (m-1) + m(m-1) + mn; the Coxian
# competing-risks model of Lindqvist (alpha = e_1, bidiagonal T) has (m-1) + mn.
# In both cases the diagonal of T is fixed by the zero-row-sum constraint.
npar_maph(m) = (m - 1) + m * (m - 1) + m * n
npar_cox(m) = (m - 1) + m * n
crit(ll, p) = (-2ll + 2p, -2ll + p * log(L))

μ̄ = (sum(first.(events)) + sum(cens)) / length(events)
π0 = [count(e -> e[2] == k, events) / length(events) for k in 1:n]

# ---- Coxian competing-risks class (Lindqvist's model) --------------------
# alpha = e_1, upper-bidiagonal T, full m x n absorption matrix D. Our EM
# preserves the zeros of alpha and of the off-diagonal of T, so a Coxian-
# patterned start keeps the fit inside exactly this class.
function coxian_maph(m, λ, cont, ρ)
    α = zeros(m); α[1] = 1.0
    T = zeros(m, m); D = zeros(m, n)
    for i in 1:m
        T[i, i] = -λ[i]
        c = i < m ? cont[i] : 0.0
        i < m && (T[i, i + 1] = λ[i] * c)
        for k in 1:n
            D[i, k] = λ[i] * (1 - c) * ρ[i, k]
        end
    end
    return MAPHDist(α, T, D)
end

function fit_coxian(m; maxiter = 3000, tol = 1e-10)
    best = nothing; bestll = -Inf
    for spread in (1.2, 1.6, 2.2), c in (0.4, 0.6, 0.8)
        λ0 = [spread^(m - i) / μ̄ for i in 1:m]
        d0 = coxian_maph(m, λ0, fill(c, max(m - 1, 1)), repeat(π0', m))
        f = try
            fit_mle(MAPHDist, events; init = d0, censored = cens,
                    maxiter = maxiter, tol = tol)
        catch
            continue
        end
        ll = loglik(f)
        ll > bestll && (bestll = ll; best = f)
    end
    return best, bestll
end

# ---- general MAPH: multi-start ------------------------------------------
# The likelihood is multimodal, so the iteration is sensitive to its start
# (Section 6.2), so each order is fitted from a fixed panel of starting points
# and the best likelihood is kept: the two built-in initializations, a slightly
# densified Coxian fit of the same order, and random dense generators.
function densify(d, ε)
    m = nphases(d)
    T = Matrix(subgenerator(d)); D = Matrix(exit_rate_matrix(d))
    q = -diag(T)
    for i in 1:m, j in 1:m
        i != j && (T[i, j] += ε * q[i] / (m - 1))
    end
    for i in 1:m
        T[i, i] = -(sum(T[i, :]) - T[i, i] + sum(D[i, :]))
    end
    α = collect(Float64, Vector(initial_prob(d)))
    α .= (1 - ε) .* α .+ ε / m
    return MAPHDist(α ./ sum(α), T, D)
end

function random_maph(rng, m)
    q = (0.2 .+ 1.8 .* rand(rng, m)) ./ μ̄
    T = zeros(m, m); D = zeros(m, n)
    for i in 1:m
        w = rand(rng, m + n); w ./= sum(w)
        for j in 1:m
            i != j && (T[i, j] = q[i] * w[j])
        end
        for k in 1:n
            D[i, k] = q[i] * w[m + k]
        end
        T[i, i] = -(sum(T[i, :]) - T[i, i] + sum(D[i, :]))
    end
    α = rand(rng, m); α ./= sum(α)
    return MAPHDist(α, T, D)
end

function fit_general(m, coxfit; nrandom = 20, maxiter = 3000, tol = 1e-10)
    rng = MersenneTwister(1000 + m)
    starts = Any[]
    push!(starts, PTDF.maph_simplified_init(m, events; censored = cens))
    m >= 2 && push!(starts, densify(coxfit, 0.01), densify(coxfit, 0.05),
                    densify(coxfit, 0.2))
    append!(starts, [random_maph(rng, m) for _ in 1:nrandom])
    # A Coxian fit is itself a MAPH of the same order, so it is a legitimate
    # member of the panel and guards against the general run landing lower.
    best, bestll = coxfit, loglik(coxfit)
    for d0 in starts
        f = try
            fit_mle(MAPHDist, events; init = d0, censored = cens,
                    maxiter = maxiter, tol = tol)
        catch
            continue
        end
        ll = loglik(f)
        ll > bestll && (bestll = ll; best = f)
    end
    return best, bestll
end

mrange = 1:5
coxfits = Dict{Int, Any}(); genfits = Dict{Int, Any}()
for m in mrange
    coxfits[m] = fit_coxian(m)
    genfits[m] = fit_general(m, coxfits[m][1])
end

println("\n== Order selection, all 650 records, censored EM, day scale ==")
println("  general MAPH_{m,2}                          Coxian_{m,2} (Lindqvist's class)")
println("  m   loglik      #par  AIC       BIC         loglik      #par  AIC       BIC")
for m in mrange
    llg, llc = genfits[m][2], coxfits[m][2]
    ag, bg = crit(llg, npar_maph(m)); ac, bc = crit(llc, npar_cox(m))
    @printf("  %-3d %-11.2f %-5d %-9.2f %-11.2f %-11.2f %-5d %-9.2f %-9.2f\n",
            m, llg, npar_maph(m), ag, bg, llc, npar_cox(m), ac, bc)
end
bestg = argmin(Dict(m => crit(genfits[m][2], npar_maph(m))[1] for m in mrange))
bestg_bic = argmin(Dict(m => crit(genfits[m][2], npar_maph(m))[2] for m in mrange))
bestc = argmin(Dict(m => crit(coxfits[m][2], npar_cox(m))[1] for m in mrange))
println("  -> general MAPH: AIC-best m = ", bestg, ", BIC-best m = ", bestg_bic)
println("  -> Coxian:       AIC-best m = ", bestc)
for m in mrange
    @printf("     m=%d  sup|F-F_AJ|  general %s   Coxian %s\n", m,
            string(round.(supdist(genfits[m][1]); digits = 4)),
            string(round.(supdist(coxfits[m][1]); digits = 4)))
end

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

println("\n== Head-to-head at m = 3, all 650 records, day scale ==")
for (lab, d, p) in [("Lindqvist (2022) published", lind, npar_cox(mL)),
                    ("Coxian_{3,2} refitted here", coxfits[mL][1], npar_cox(mL)),
                    ("general MAPH_{3,2} here", genfits[mL][1], npar_maph(mL))]
    a, b = crit(loglik(d), p)
    @printf("  %-28s loglik = %9.2f  #par = %-3d AIC = %8.2f  BIC = %8.2f\n",
            lab, loglik(d), p, a, b)
    @printf("  %-28s P(κ=k) = %s   E[τ] = %.2f d   sup|F-F_AJ| = %s\n", "",
            string(round.(marginal_absorption(d); digits = 4)),
            mean(PHDist(d)), string(round.(supdist(d); digits = 4)))
end

println("\n  fitted Coxian_{3,2} generator (day scale):")
println("    α = ", round.(Vector(initial_prob(coxfits[mL][1])); digits = 6))
Tc = Matrix(subgenerator(coxfits[mL][1])); Dc = Matrix(exit_rate_matrix(coxfits[mL][1]))
for i in 1:mL
    println("    T[", i, ",:] = ", round.(Tc[i, :]; digits = 4),
            "   D[", i, ",:] = ", round.(Dc[i, :]; digits = 4))
end
@printf("    Coxian pattern retained: max |T below diagonal| = %.3g\n",
        maximum([abs(Tc[i, j]) for i in 1:mL, j in 1:mL if j < i]; init = 0.0))

# ---- what ignoring the censoring costs -----------------------------------
println("\n== Censored records dropped instead (same order m = ", bestg, ") ==")
function fit_dropping(m)
    best = nothing; bestll = -Inf
    for d0 in vcat([PTDF.maph_simplified_init(m, events)],
                   [random_maph(MersenneTwister(50 + i), m) for i in 1:20])
        f = try
            fit_mle(MAPHDist, events; init = d0, maxiter = 3000, tol = 1e-10)
        catch
            continue
        end
        ll = loglik(f)                  # scored on ALL 650, censoring included
        ll > bestll && (bestll = ll; best = f)
    end
    return best, bestll
end
dropbest, dropll = fit_dropping(bestg)
@printf("  loglik on all 650 = %.2f   (censored fit %.2f, gap %.2f)\n",
        dropll, genfits[bestg][2], genfits[bestg][2] - dropll)
println("  P(κ=k) = ", round.(marginal_absorption(dropbest); digits = 4),
        "  (censored fit ", round.(marginal_absorption(genfits[bestg][1]); digits = 4), ")")
@printf("  E[τ] = %.2f d  (censored fit %.2f d)\n",
        mean(PHDist(dropbest)), mean(PHDist(genfits[bestg][1])))
println("  sup|F-F_AJ| = ", round.(supdist(dropbest); digits = 4))

# ---- figure coordinates --------------------------------------------------
# The figure compares the three m = 3 fits against the data on two footings:
# the sub-distribution functions F(u,k), and the sub-densities f(u,k). The
# nonparametric reference for the former is the empirical sub-distribution
# (ECDF) rather than Aalen-Johansen; with 6 of 650 records censored the two are
# indistinguishable at plot resolution, and the gap is reported above. For the
# latter the reference is a histogram of the observed event times per cause,
# scaled to a density on the whole sample so that it is directly comparable
# with f(u,k) = alpha exp(Tu) D_k.
open(joinpath(@__DIR__, "icu_censored_fig.txt"), "w") do io
    ug = collect(range(0.0, 80.0; length = 41))
    ajf = aalen_johansen(allobs, n, ug)
    empf = [count(e -> e[1] <= u && e[2] == k, allobs) / L for u in ug, k in 1:n]
    println(io, "best_m_aic=", bestg, " best_m_bic=", bestg_bic)
    println(io, "# sup|ECDF - AalenJohansen| per cause: ",
            round.([maximum(abs.(empf[:, k] .- ajf[:, k])) for k in 1:n]; digits = 5))

    # --- sub-distribution functions -------------------------------------
    for k in 1:n
        for (tag, d) in [("ECDF", nothing), ("AJ", :aj), ("MAPH3", genfits[mL][1]),
                         ("COX", coxfits[mL][1]), ("LIND", lind)]
            print(io, "F_", tag, k, ": ")
            for (j, u) in enumerate(ug)
                v = d === nothing ? empf[j, k] : (d === :aj ? ajf[j, k] : cdf(d, u, k))
                @printf(io, "(%.0f,%.4f)", u, v)
            end
            println(io)
        end
    end

    # --- sub-densities ---------------------------------------------------
    # Histogram of observed event times per cause, on the whole sample of L, so
    # the bar heights estimate f(u,k) directly. Censored records contribute to
    # the denominator only, which is the same convention as the ECDF above.
    bw = 2.0
    edges = collect(0.0:bw:80.0)
    for k in 1:n
        h = zeros(length(edges) - 1)
        for (t, kk) in allobs
            kk == k || continue
            t >= 80.0 && continue
            b = clamp(floor(Int, t / bw) + 1, 1, length(h))
            h[b] += 1
        end
        h ./= (L * bw)
        print(io, "HIST", k, ": ")
        for b in 1:length(h)
            @printf(io, "(%.1f,%.5f)", (edges[b] + edges[b + 1]) / 2, h[b])
        end
        println(io)
    end
    # Fitted sub-densities on a fine grid: f(u,k) = alpha exp(Tu) D_k.
    ufine = collect(range(0.0, 80.0; length = 161))
    subpdf(d, u, k) = only(Vector(initial_prob(d))' *
                           exp(Matrix(subgenerator(d)) * u) *
                           Matrix(exit_rate_matrix(d))[:, k])
    for k in 1:n
        for (tag, d) in [("MAPH3", genfits[mL][1]), ("COX", coxfits[mL][1]),
                         ("LIND", lind)]
            print(io, "f_", tag, k, ": ")
            for u in ufine
                @printf(io, "(%.1f,%.5f)", u, subpdf(d, u, k))
            end
            println(io)
        end
    end
end
println("\nwrote icu_censored_fig.txt")
