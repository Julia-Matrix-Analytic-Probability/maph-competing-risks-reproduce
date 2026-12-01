# 10-fold cross-validation for the independent clocks (cause-specific hazards) model,
# on the same stratified folds as cv.jl. On each training part every clock is fitted
# alone by the censored PH EM (other-cause events censored), with the CV settings of
# cv.jl (10 starts, best 2 to 1500 iterations). Each pair of clocks is combined into
# the product-space MAPH and scored on the held-out records.
#
# usage: julia --project=. cv_clocks.jl pbc_cr.csv        (all folds)
include(joinpath(@__DIR__, "common.jl"))

data = ARGS[1]; stem = splitext(data)[1]
folds = length(ARGS) >= 2 ? [parse(Int, ARGS[2])] : collect(1:10)
const K = 10
events, cens, n = load_cr(data); n == 2 || error("two causes assumed")
recs = records(events, cens)

"""Stratified fold labels, identical to cv.jl."""
function fold_labels(recs, K)
    lab = zeros(Int, length(recs)); rng = StableRNG(2024)
    for k in unique(last.(recs))
        idx = shuffle(rng, findall(r -> r[2] == k, recs))
        for (j, i) in enumerate(idx); lab[i] = mod1(j, K); end
    end
    lab
end
lab = fold_labels(recs, K)
kron_sum(A, B) = kron(A, Matrix(I, size(B)...)) + kron(Matrix(I, size(A)...), B)

function fit_clock(tev, tce, k, mk, seed)
    ev = [(t, 1) for (t, kk) in tev if kk == k]
    ce = vcat([t for (t, kk) in tev if kk != k], tce)
    f, _ = fit_structure(dense_structure(mk, 1), ev, ce; starts = 10, keep = 2, maxiter = 1500,
                         rng = StableRNG(seed))
    Vector(initial_prob(f)), Matrix(subgenerator(f))
end

mkpath(joinpath(HERE, "results"))
for fold in folds
    train = recs[lab .!= fold]; test = recs[lab .== fold]
    tev, tce = split_records(train)
    c1 = Dict(m1 => fit_clock(tev, tce, 1, m1, 1000fold + 31 + m1) for m1 in 1:3)
    c2 = Dict(m2 => fit_clock(tev, tce, 2, m2, 1000fold + 62 + m2) for m2 in 1:4)
    out = joinpath(HERE, "results", "cv_clocks_$(stem)_fold$(fold).csv")
    open(out, "w") do io
        println(io, "data,fold,model,m,split,npar,train_loglik,test_loglik,n_test")
        for m1 in 1:3, m2 in 1:4
            (α1, T1), (α2, T2) = c1[m1], c2[m2]
            α = kron(α1, α2); T = kron_sum(T1, T2)
            D = hcat(kron(-T1 * ones(m1), ones(m2)), kron(ones(m1), -T2 * ones(m2)))
            p = sum(mk -> (mk - 1) + mk * (mk - 1) + mk, (m1, m2))
            α = α ./ sum(α)
            @printf(io, "%s,%d,clocks%dx%d,%d,%dx%d,%d,%.4f,%.4f,%d\n", data, fold, m1, m2,
                    m1 * m2, m1, m2, p, loglik(α, T, D, train), loglik(α, T, D, test), length(test))
        end
    end
    println("wrote ", out); flush(stdout)
end
