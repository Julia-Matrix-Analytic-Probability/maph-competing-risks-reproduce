# Shared code for the shared-vs-separate MAPH experiments on PBC and MGUS2.
#
# Data convention: each record is (time, cause), cause 0 = right-censored.
# All models are MAPH sparsity structures. The EM preserves zeros, so a
# structure is fitted by starting from a random point with that pattern.

using PhaseTypeDistributions, PhaseTypeDistributionsFitting, Distributions
using LinearAlgebra, Random, StableRNGs, DelimitedFiles, Printf, Statistics

const HERE = @__DIR__

# ---------------------------------------------------------------- data
"""Load a competing-risks CSV. Returns (events, cens, n) with events as
(time, cause) pairs for observed causes and cens the censoring times."""
function load_cr(name)
    raw, _ = readdlm(joinpath(HERE, name), ',', Any; header = true)
    t = Float64.(raw[:, 1]); k = Int.(raw[:, 2])
    events = [(t[i], k[i]) for i in eachindex(t) if k[i] > 0]
    cens = [t[i] for i in eachindex(t) if k[i] == 0]
    return events, cens, maximum(k)
end

records(events, cens) = vcat([(t, k) for (t, k) in events], [(c, 0) for c in cens])
split_records(recs) = ([(t, k) for (t, k) in recs if k > 0], [t for (t, k) in recs if k == 0])

# ---------------------------------------------------------------- likelihood
"""Observed-data log-likelihood: log(α e^{Tt} D_k) per event and
log(α e^{Tc} 1) per censored record. Tied records share one exponential."""
function loglik(α, T, D, recs)
    ll = 0.0
    cache = Dict{Float64, Vector{Float64}}()
    for (t, k) in recs
        a = get!(() -> vec(α' * exp(T * t)), cache, t)
        v = k > 0 ? dot(a, view(D, :, k)) : sum(a)
        ll += log(max(v, 1e-300))
    end
    return ll
end
loglik(d::MAPHDist, recs) =
    loglik(Vector(initial_prob(d)), Matrix(subgenerator(d)), Matrix(exit_rate_matrix(d)), recs)

# ---------------------------------------------------------------- structures
# A structure is (amask, Tmask, Dmask, afixed). Tmask marks allowed off-diagonal
# entries of T. afixed = true means α is fixed (Coxian α = e₁, no free entries).
struct Structure
    name::String
    m::Int
    split::Vector{Int}          # block sizes, for separate / shared front end
    amask::BitVector
    Tmask::BitMatrix
    Dmask::BitMatrix
    afixed::Bool
end

npar(s::Structure) = (s.afixed ? 0 : sum(s.amask) - 1) + sum(s.Tmask) + sum(s.Dmask)

function dense_structure(m, n)
    T = trues(m, m); for i in 1:m; T[i, i] = false; end
    Structure("dense", m, Int[], trues(m), T, trues(m, n), false)
end

function uppertri_structure(m, n)
    T = falses(m, m); for i in 1:m, j in i+1:m; T[i, j] = true; end
    Structure("acyclic", m, Int[], trues(m), T, trues(m, n), false)
end

function coxian_structure(m, n)
    T = falses(m, m); for i in 1:m-1; T[i, i+1] = true; end
    a = falses(m); a[1] = true
    Structure("coxian", m, Int[], a, T, trues(m, n), true)
end

"""Separate: block k (size split[k]) is a dense phase-type block that absorbs
only into cause k. Nothing is shared. α is free on all phases."""
function separate_structure(split)
    m = sum(split); n = length(split)
    T = falses(m, m); D = falses(m, n); lo = 1
    for (k, mk) in enumerate(split)
        r = lo:lo+mk-1
        for i in r, j in r; i != j && (T[i, j] = true); end
        D[r, k] .= true; lo += mk
    end
    Structure("separate", m, collect(split), trues(m), T, D, false)
end

"""Shared front end: phase 1 is shared. It can absorb into any cause or move
into any block phase. Block k (size split[k]) is dense inside and absorbs only
into cause k. α is free on all phases, so this nests the separate model."""
function frontend_structure(split)
    nb = sum(split); m = nb + 1; n = length(split)
    T = falses(m, m); D = falses(m, n)
    T[1, 2:m] .= true; D[1, :] .= true; lo = 2
    for (k, mk) in enumerate(split)
        r = lo:lo+mk-1
        for i in r, j in r; i != j && (T[i, j] = true); end
        D[r, k] .= true; lo += mk
    end
    Structure("frontend", m, collect(split), trues(m), T, D, false)
end

"""All splits of m into n positive parts."""
function splits(m, n)
    n == 1 && return [[m]]
    out = Vector{Vector{Int}}()
    for a in 1:m-n+1, rest in splits(m - a, n - 1)
        push!(out, vcat(a, rest))
    end
    out
end

# ---------------------------------------------------------------- starts
"""Random start with the sparsity of s. Exit rates are drawn on the scale
1/μ̄ and split over the allowed targets by uniform random weights."""
function random_start(rng, s::Structure, μ̄)
    m = s.m; n = size(s.Dmask, 2)
    T = zeros(m, m); D = zeros(m, n)
    for i in 1:m
        q = (0.2 + 1.8 * rand(rng)) * m / μ̄
        w = vcat([s.Tmask[i, j] ? rand(rng) : 0.0 for j in 1:m],
                 [s.Dmask[i, k] ? rand(rng) : 0.0 for k in 1:n])
        sum(w) == 0 && error("phase $i has no exit in structure $(s.name)")
        w ./= sum(w)
        for j in 1:m; T[i, j] = q * w[j]; end
        for k in 1:n; D[i, k] = q * w[m + k]; end
        T[i, i] = -q
    end
    α = s.afixed ? Float64.(s.amask) : [s.amask[i] ? rand(rng) + 0.1 : 0.0 for i in 1:m]
    α ./= sum(α)
    return MAPHDist(α, T, D)
end

"""Exposure per event: total follow-up over the number of events."""
exposure_scale(events, cens) = (sum(first.(events)) + sum(cens)) / length(events)

# ---------------------------------------------------------------- fitting
"""Multi-start EM within structure s. All `starts` run for `short` iterations;
the best `keep` then run to convergence. Returns (best fit, best loglik)."""
function fit_structure(s::Structure, events, cens; starts = 20, rng = StableRNG(1),
                       short = 150, keep = 3, maxiter = 3000, tol = 1e-8)
    μ̄ = exposure_scale(events, cens)
    recs = records(events, cens)
    stage1 = Tuple{MAPHDist, Float64}[]
    for _ in 1:starts
        d0 = random_start(rng, s, μ̄)
        f = try
            fit_mle(MAPHDist, events; init = d0, censored = cens, maxiter = short, tol = tol)
        catch
            continue
        end
        push!(stage1, (f, loglik(f, recs)))
    end
    isempty(stage1) && error("all starts failed for $(s.name) m=$(s.m)")
    sort!(stage1, by = x -> -x[2])
    best, bestll = stage1[1]
    for (f0, _) in stage1[1:min(keep, end)]
        f = try
            fit_mle(MAPHDist, events; init = f0, censored = cens, maxiter = maxiter, tol = tol)
        catch
            continue
        end
        ll = loglik(f, recs)
        ll > bestll && ((best, bestll) = (f, ll))
    end
    return best, bestll
end

"""All candidate structures for a model family at total order m."""
function structures(model, m, n)
    model == "dense"    && return [dense_structure(m, n)]
    model == "acyclic"  && return [uppertri_structure(m, n)]
    model == "coxian"   && return [coxian_structure(m, n)]
    model == "separate" && return [separate_structure(sp) for sp in splits(m, n)]
    model == "frontend" && return m - 1 >= n ? [frontend_structure(sp) for sp in splits(m - 1, n)] : Structure[]
    error("unknown model $model")
end

aic(ll, p) = -2ll + 2p
bic(ll, p, N) = -2ll + p * log(N)

"""Cumulative incidence F(u,k) of a fitted MAPH on a grid."""
function cif(d::MAPHDist, grid)
    α = Vector(initial_prob(d)); T = Matrix(subgenerator(d)); D = Matrix(exit_rate_matrix(d))
    Ti = inv(T)
    [-(α' * (I - exp(T * u)) * Ti * D[:, k])[1] for u in grid, k in 1:size(D, 2)]
end

# ---------------------------------------------------------------- warm starts
spkey(s::Structure) = isempty(s.split) ? "-" : join(s.split, "+")

"""Embed fit p (named tuple α, T, D) into structure s with phase map idx (old
phase i -> new phase idx[i]). New phases get rate scale m/μ̄. Every allowed
entry then receives a share v of its row's exit rate, so EM can use it."""
function embed_fit(p, s::Structure, idx, μ̄; v = 0.01)
    m = s.m; n = size(s.Dmask, 2); T = zeros(m, m); D = zeros(m, n); α = zeros(m)
    for (i, ii) in enumerate(idx)
        α[ii] = p.α[i]
        for (j, jj) in enumerate(idx); i != j && (T[ii, jj] = p.T[i, j]); end
        D[ii, :] .= p.D[i, :]
    end
    T .*= s.Tmask; D .*= s.Dmask
    for i in 1:m
        allowed = count(s.Tmask[i, :]) + count(s.Dmask[i, :])
        q = sum(T[i, :]) + sum(D[i, :]); q == 0 && (q = m / μ̄)
        for j in 1:m; s.Tmask[i, j] && (T[i, j] += v * q / allowed); end
        for k in 1:n; s.Dmask[i, k] && (D[i, k] += v * q / allowed); end
        T[i, i] = -(sum(T[i, :]) + sum(D[i, :]))
    end
    α = s.afixed ? Float64.(s.amask) : (1 - v) .* α .* s.amask .+ v .* s.amask ./ count(s.amask)
    MAPHDist(α ./ sum(α), T, D)
end

"""Warm starts for s from the fits nested in it. fits: (model, m, split) => (α,T,D,...)."""
function warm_starts(fits, s::Structure, μ̄)
    m = s.m; out = MAPHDist[]
    add(key, idx) = haskey(fits, key) && push!(out, embed_fit(fits[key], s, idx, μ̄))
    if s.name in ("acyclic", "dense")
        add(("coxian", m, "-"), 1:m)
        s.name == "dense" && add(("acyclic", m, "-"), 1:m)
        if s.name == "dense"
            for (mo, mm, sp) in collect(keys(fits))
                mm == m && mo in ("separate", "frontend") && add((mo, m, sp), 1:m)
            end
        end
    end
    s.name == "frontend" && add(("separate", m - 1, spkey(s)), 2:m)
    if s.name in ("coxian", "acyclic", "dense")
        add((s.name, m - 1, "-"), 1:m-1)
    else
        off = s.name == "frontend" ? 1 : 0
        for k in eachindex(s.split)
            s.split[k] > 1 || continue
            sp = copy(s.split); sp[k] -= 1
            idx = collect(1:off)
            for kk in eachindex(sp); append!(idx, off + sum(s.split[1:kk-1]) .+ (1:sp[kk])); end
            add((s.name, m - 1, join(sp, "+")), idx)
        end
    end
    out
end

const NEST_ORDER = ["coxian", "acyclic", "separate", "frontend", "dense"]

"""Fit every structure of the given families and orders, in nesting order, from
random starts plus warm starts from nested fits. Returns the fits dict."""
function fit_all(events, cens, n; families = NEST_ORDER, orders = 3:6, starts = 10,
                 keep = 2, maxiter = 1500, seed = 1)
    μ̄ = exposure_scale(events, cens); recs = records(events, cens)
    fits = Dict{Tuple{String, Int, String}, Any}()
    for model in filter(in(families), NEST_ORDER), m in orders, (j, s) in enumerate(structures(model, m, n))
        f, ll = fit_structure(s, events, cens; starts = starts, keep = keep, maxiter = maxiter,
                              rng = StableRNG(seed + 100m + j))
        for d0 in warm_starts(fits, s, μ̄)
            g = try fit_mle(MAPHDist, events; init = d0, censored = cens, maxiter = maxiter, tol = 1e-8)
                catch; continue; end
            lg = loglik(g, recs); lg > ll && ((f, ll) = (g, lg))
        end
        fits[(model, m, spkey(s))] = (α = Vector(initial_prob(f)), T = Matrix(subgenerator(f)),
                                      D = Matrix(exit_rate_matrix(f)), ll = ll, npar = npar(s))
    end
    fits
end
