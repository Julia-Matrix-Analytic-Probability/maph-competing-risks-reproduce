# Collect the full-data fits into one table per dataset, pick each model family's
# AIC-best fit (order and split), and export its CIFs on the Aalen-Johansen grid.
#
# usage: julia --project=. summarize.jl
include(joinpath(@__DIR__, "common.jl"))
using Serialization

const RES = joinpath(HERE, "results")
const FAMILIES = ["separate", "frontend", "coxian", "acyclic", "dense"]

for (data, ajfile) in [("pbc_cr", "pbc_aj.csv"), ("mgus2_cr", "mgus2_aj.csv")]
    rows = Any[]
    for f in filter(x -> startswith(x, "full_$(data)_") && endswith(x, ".csv"), readdir(RES))
        tab, _ = readdlm(joinpath(RES, f), ',', Any; header = true)
        for r in eachrow(tab); push!(rows, r); end
    end
    isempty(rows) && continue
    # table: best split per (model, m)
    best = Dict{Tuple{String, Int}, Any}()
    for r in rows
        key = (String(r[2]), Int(r[3]))
        (!haskey(best, key) || r[6] > best[key][6]) && (best[key] = r)
    end
    out = joinpath(RES, "table_$(data).csv")
    open(out, "w") do io
        println(io, "model,m,split,npar,loglik,aic,bic")
        for model in FAMILIES, m in 3:6
            haskey(best, (model, m)) || continue
            r = best[(model, m)]
            @printf(io, "%s,%d,%s,%d,%.2f,%.2f,%.2f\n", model, m, r[4], r[5], r[6], r[7], r[8])
        end
    end
    println("wrote ", out)

    # CIFs of each family's AIC-best fit
    grid = Float64.(readdlm(joinpath(HERE, ajfile), ',', Any; header = true)[1][:, 1])
    open(joinpath(RES, "cif_$(data).csv"), "w") do io
        println(io, "model,m,split,time,cif1,cif2")
        for model in FAMILIES
            cand = [best[(model, m)] for m in 3:6 if haskey(best, (model, m))]
            isempty(cand) && continue
            r = cand[argmin([c[7] for c in cand])]
            fits = deserialize(joinpath(RES, "full_$(data)_$(model)_$(Int(r[3])).jls"))
            p = fits[string(r[4])]
            F = cif(MAPHDist(p.α, p.T, p.D), grid)
            for (i, u) in enumerate(grid)
                @printf(io, "%s,%d,%s,%.4f,%.6f,%.6f\n", model, r[3], r[4], u, F[i, 1], F[i, 2])
            end
        end
    end
    println("wrote ", joinpath(RES, "cif_$(data).csv"))
end
