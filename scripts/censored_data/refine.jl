# Warm-start refinement of the full-data fits. Each structure is restarted from
# the best fits of the models nested in it (embedded and lightly densified within
# the target's sparsity), so that a larger model is never fitted worse than a
# model it contains. Passes run in nesting order so improvements propagate.
#
# usage: julia --project=. refine.jl pbc_cr.csv
include(joinpath(@__DIR__, "common.jl"))
using Serialization

data = ARGS[1]
events, cens, n = load_cr(data)
recs = records(events, cens); N = length(recs)
const RES = joinpath(HERE, "results")
tagof(model, m) = "$(splitext(data)[1])_$(model)_$(m)"
spkey(s::Structure) = isempty(s.split) ? "-" : join(s.split, "+")

# all current fits: (model, m, split) => named tuple
fits = Dict{Tuple{String, Int, String}, Any}()
for model in ["separate", "frontend", "coxian", "acyclic", "dense"], m in 3:6
    f = joinpath(RES, "full_$(tagof(model, m)).jls")
    isfile(f) || continue
    for (sp, p) in deserialize(f); fits[(model, m, sp)] = p; end
end

"""Embed fit p into structure s, with phase map idx (old phase i -> new phase idx[i]).
New phases get rate scale 1/μ̄ spread over their allowed targets. Then every
allowed entry receives a share v of its row's exit rate, so EM can use it."""
function embed(p, s::Structure, idx, μ̄; v = 0.01)
    m = s.m; T = zeros(m, m); D = zeros(m, n); α = zeros(m)
    for (i, ii) in enumerate(idx)
        α[ii] = p.α[i]
        for (j, jj) in enumerate(idx); i != j && (T[ii, jj] = p.T[i, j]); end
        D[ii, :] .= p.D[i, :]
    end
    T .*= s.Tmask; D .*= s.Dmask                       # drop anything outside the mask
    for i in 1:m
        allowed = count(s.Tmask[i, :]) + count(s.Dmask[i, :])
        q = sum(T[i, :]) + sum(D[i, :])
        q == 0 && (q = m / μ̄)                          # a new phase
        for j in 1:m; s.Tmask[i, j] && (T[i, j] += v * q / allowed); end
        for k in 1:n; s.Dmask[i, k] && (D[i, k] += v * q / allowed); end
        T[i, i] = -(sum(T[i, :]) + sum(D[i, :]))
    end
    α = s.afixed ? Float64.(s.amask) : (1 - v) .* α .* s.amask .+ v .* s.amask ./ count(s.amask)
    MAPHDist(α ./ sum(α), T, D)
end

"""Warm starts for structure s from the fits nested in it."""
function warm_starts(s::Structure, μ̄)
    m = s.m; out = MAPHDist[]
    add(key, idx) = haskey(fits, key) && push!(out, embed(fits[key], s, idx, μ̄))
    if s.name in ("acyclic", "dense")
        add(("coxian", m, "-"), 1:m)
        s.name == "dense" && add(("acyclic", m, "-"), 1:m)
        s.name == "dense" && for (mo, mm, sp) in collect(keys(fits))
            mm == m && mo in ("separate", "frontend") && add((mo, m, sp), 1:m)
        end
    end
    if s.name == "frontend"                            # separate(split) at m-1, behind a new front phase
        add(("separate", m - 1, spkey(s)), 2:m)
    end
    # same family, one phase fewer
    if s.name in ("coxian", "acyclic", "dense")
        add((s.name, m - 1, "-"), 1:m-1)
    elseif s.name in ("separate", "frontend")
        off = s.name == "frontend" ? 1 : 0
        for k in eachindex(s.split)                     # one fewer phase in block k
            s.split[k] > 1 || continue
            sp = copy(s.split); sp[k] -= 1
            idx = Int[]; append!(idx, 1:off)
            for kk in eachindex(sp)
                base = off + sum(s.split[1:kk-1])
                append!(idx, base .+ (1:sp[kk]))
            end
            add((s.name, m - 1, join(sp, "+")), idx)
        end
    end
    out
end

μ̄ = exposure_scale(events, cens)
order = [("coxian", m) for m in 3:6]
append!(order, [("acyclic", m) for m in 3:6])
append!(order, [("separate", m) for m in 3:6])
append!(order, [("frontend", m) for m in 3:6])
append!(order, [("dense", m) for m in 3:6])

for (model, m) in order
    changed = false
    for s in structures(model, m, n)
        key = (model, m, spkey(s))
        old = get(fits, key, (ll = -Inf,)).ll
        for d0 in warm_starts(s, μ̄)
            f = try
                fit_mle(MAPHDist, events; init = d0, censored = cens, maxiter = 3000, tol = 1e-5)
            catch
                continue
            end
            ll = loglik(f, recs)
            if ll > get(fits, key, (ll = -Inf,)).ll + 1e-6
                fits[key] = (α = Vector(initial_prob(f)), T = Matrix(subgenerator(f)),
                             D = Matrix(exit_rate_matrix(f)), ll = ll, npar = npar(s))
                changed = true
            end
        end
        @printf("%-9s m=%d %-5s  %.4f -> %.4f\n", model, m, spkey(s), old, fits[key].ll); flush(stdout)
    end
    # rewrite this (model, m) result files
    rows = [(sp, p) for ((mo, mm, sp), p) in fits if mo == model && mm == m]
    open(joinpath(RES, "full_$(tagof(model, m)).csv"), "w") do io
        println(io, "data,model,m,split,npar,loglik,aic,bic,seconds")
        for (sp, p) in rows
            @printf(io, "%s,%s,%d,%s,%d,%.4f,%.3f,%.3f,0\n", data, model, m, sp, p.npar, p.ll,
                    aic(p.ll, p.npar), bic(p.ll, p.npar, N))
        end
    end
    serialize(joinpath(RES, "full_$(tagof(model, m)).jls"), Dict(sp => p for (sp, p) in rows))
end
