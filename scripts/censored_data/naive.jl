# The "fit each cause separately" shortcut under censoring: fit cause k's
# phase-type block to the cause-k event times only (censored records dropped),
# and weight the blocks by the observed cause proportions d_k / d. Compare with
# the separate (block-diagonal) MAPH fitted jointly by the censored EM, with the
# AIC-best shared fit, and with Aalen-Johansen.
#
# usage: julia --project=. naive.jl mgus2_cr.csv
include(joinpath(@__DIR__, "common.jl"))
using Serialization

data = ARGS[1]; stem = splitext(data)[1]
events, cens, n = load_cr(data)
recs = records(events, cens)
RES = joinpath(HERE, "results")
tab, _ = readdlm(joinpath(RES, "table_$(stem).csv"), ',', Any; header = true)

# the separate model's AIC-best order and split
sep = tab[tab[:, 1] .== "separate", :]
r = sep[argmin(sep[:, 6]), :]
msep, sp = Int(r[2]), parse.(Int, split(string(r[3]), "+"))
println("separate AIC-best: m=$msep split=$(join(sp, "+"))")

# naive: one block per cause, events of that cause only
blocks = []
for k in 1:n
    ev_k = [(t, 1) for (t, kk) in events if kk == k]
    s = dense_structure(sp[k], 1)
    f, _ = fit_structure(s, ev_k, Float64[]; starts = 20, rng = StableRNG(7k))
    push!(blocks, f)
end
dk = [count(e -> e[2] == k, events) for k in 1:n]; pk = dk ./ sum(dk)
m = sum(sp); α = zeros(m); T = zeros(m, m); D = zeros(m, n); lo = 1
for k in 1:n
    b = blocks[k]; r_ = lo:lo+sp[k]-1
    α[r_] = pk[k] .* Vector(initial_prob(b)); T[r_, r_] = Matrix(subgenerator(b))
    D[r_, k] = Matrix(exit_rate_matrix(b))[:, 1]; global lo += sp[k]
end
naive = MAPHDist(α, T, D)
@printf("naive: pi = %s   loglik on all records = %.2f\n", string(round.(pk; digits = 3)), loglik(naive, recs))

# joint censored-EM fits from the full-data results
function load_fit(model, m, sp)
    p = deserialize(joinpath(RES, "full_$(stem)_$(model)_$(m).jls"))[sp]
    MAPHDist(p.α, p.T, p.D), p.ll
end
joint, lljoint = load_fit("separate", msep, join(sp, "+"))
@printf("joint separate (censored EM): loglik = %.2f\n", lljoint)
shr = tab[tab[:, 1] .!= "separate", :]
best = shr[argmin(shr[:, 6]), :]
shared, llshared = load_fit(string(best[1]), Int(best[2]), string(best[3]))
@printf("AIC-best shared: %s m=%d (%s) loglik = %.2f\n", best[1], best[2], best[3], llshared)

ajfile = stem == "pbc_cr" ? "pbc_aj.csv" : "mgus2_aj.csv"
aj, _ = readdlm(joinpath(HERE, ajfile), ',', Any; header = true)
grid = Float64.(aj[:, 1])
open(joinpath(RES, "naive_$(stem).csv"), "w") do io
    println(io, "fit,time,cif1,cif2")
    for (name, d) in [("naive", naive), ("joint_separate", joint), ("best_shared", shared)]
        F = cif(d, grid)
        for (i, u) in enumerate(grid); @printf(io, "%s,%.4f,%.6f,%.6f\n", name, u, F[i, 1], F[i, 2]); end
    end
end
# sup distance to Aalen-Johansen per cause
for (name, d) in [("naive", naive), ("joint_separate", joint), ("best_shared", shared)]
    F = cif(d, grid)
    @printf("%-15s sup|F-AJ| = %s\n", name,
            string(round.([maximum(abs.(F[:, k] .- Float64.(aj[:, k+1]))) for k in 1:n]; digits = 4)))
end
