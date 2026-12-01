# 10-fold cross-validated held-out log-likelihood for one (dataset, fold).
# Folds are stratified by outcome (censored / cause 1 / cause 2). For split-based
# models the split is chosen on the training part by training log-likelihood.
# Censored held-out records contribute log S(c).
#
# usage: julia --project=. cv.jl pbc_cr.csv 3
include(joinpath(@__DIR__, "common.jl"))

data, fold = ARGS[1], parse(Int, ARGS[2])
# A lock per fold lets several queues share the folds without repeating one.
lockfile = joinpath(@__DIR__, "results", "cv_$(splitext(data)[1])_fold$(fold).lock")
if isfile(lockfile)
    println("fold $fold already taken; skipping"); exit(0)
end
mkpath(dirname(lockfile)); touch(lockfile)
const K = 10
const MODELS = ["separate", "frontend", "coxian", "dense"]
const ORDERS = length(ARGS) >= 3 ? (3:parse(Int, ARGS[3])) : (3:6)

events, cens, n = load_cr(data)
recs = records(events, cens)

"""Stratified fold labels, fixed by seed so every job sees the same folds."""
function fold_labels(recs, K)
    lab = zeros(Int, length(recs)); rng = StableRNG(2024)
    for k in unique(last.(recs))
        idx = shuffle(rng, findall(r -> r[2] == k, recs))
        for (j, i) in enumerate(idx); lab[i] = mod1(j, K); end
    end
    lab
end
lab = fold_labels(recs, K)
train = recs[lab .!= fold]; test = recs[lab .== fold]
tev, tce = split_records(train)

mkpath(joinpath(HERE, "results"))
fits = fit_all(tev, tce, n; families = vcat(MODELS, ["acyclic"]), orders = ORDERS,
               starts = 10, keep = 2, maxiter = 1500, seed = 1000fold)
out = joinpath(HERE, "results", "cv_$(splitext(data)[1])_fold$(fold).csv")
open(out, "w") do io
    println(io, "data,fold,model,m,split,npar,train_loglik,test_loglik,n_test")
    for m in ORDERS, model in MODELS
        cand = [(k, p) for (k, p) in fits if k[1] == model && k[2] == m]
        isempty(cand) && continue
        (k, p) = cand[argmax([c[2].ll for c in cand])]
        @printf(io, "%s,%d,%s,%d,%s,%d,%.4f,%.4f,%d\n", data, fold, model, m, k[3], p.npar, p.ll,
                loglik(p.α, p.T, p.D, test), length(test))
    end
end
println("wrote ", out)
