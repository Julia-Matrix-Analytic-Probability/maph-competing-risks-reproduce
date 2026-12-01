# Full-data fits for one (dataset, model, m). Every split of a split-based model
# is fitted. Writes one CSV row per structure to results/full_<data>_<model>_<m>.csv
# and serializes the fits for the CIF plots and the bootstrap.
#
# usage: julia --project=. fit_full.jl pbc_cr.csv separate 4
include(joinpath(@__DIR__, "common.jl"))
using Serialization

data, model, m = ARGS[1], ARGS[2], parse(Int, ARGS[3])
events, cens, n = load_cr(data)
recs = records(events, cens); N = length(recs)
mkpath(joinpath(HERE, "results"))
tag = "$(splitext(data)[1])_$(model)_$(m)"

rows = String[]; fits = Dict{String, Any}()
for (j, s) in enumerate(structures(model, m, n))
    t = @elapsed (f, ll) = fit_structure(s, events, cens; starts = 20, rng = StableRNG(1000m + j))
    p = npar(s); sp = isempty(s.split) ? "-" : join(s.split, "+")
    push!(rows, @sprintf("%s,%s,%d,%s,%d,%.4f,%.3f,%.3f,%.1f", data, model, m, sp, p, ll,
                         aic(ll, p), bic(ll, p, N), t))
    fits[sp] = (α = Vector(initial_prob(f)), T = Matrix(subgenerator(f)),
                D = Matrix(exit_rate_matrix(f)), ll = ll, npar = p)
    println(rows[end]); flush(stdout)
end
open(joinpath(HERE, "results", "full_$tag.csv"), "w") do io
    println(io, "data,model,m,split,npar,loglik,aic,bic,seconds")
    foreach(r -> println(io, r), rows)
end
serialize(joinpath(HERE, "results", "full_$tag.jls"), fits)
