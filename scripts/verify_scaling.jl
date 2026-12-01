# Error-vs-L scaling study for the synthetic verification of Section 6.2.
#
# verify2.jl reports the same recovery errors at five sample sizes in a table;
# this script runs the same experiment over a wider grid of L and writes the
# per-L errors so they can be plotted against L. The question it answers is
# whether the errors keep decreasing at the sqrt(L) rate expected of a
# consistent estimator, or whether any of them flattens out at a positive
# level, which would indicate bias.
#
# Writes verify_scaling.csv.

using PhaseTypeDistributionsFitting, PhaseTypeDistributions
using Distributions, StableRNGs, Statistics, LinearAlgebra, Printf
const PTDF = PhaseTypeDistributionsFitting

# Same sparse MAPH_{4,3} ground truth as verify2.jl (Figure 1 of the paper).
T = [-3.0 1.0 0.0 0.0;
      0.5 -3.0 1.5 0.0;
      0.0 0.5 -3.0 1.0;
      1.0 0.0 0.5 -3.5]
D = [2.0 0.0 0.0;
     0.0 1.0 0.0;
     0.0 0.5 1.0;
     0.0 0.0 2.0]
α = [0.4, 0.3, 0.2, 0.1]
truth = MAPHDist(α, T, D)
m, n = 4, 3

π_true  = marginal_absorption(truth)
cm_true = [mean(conditional_time(truth, k)) for k in 1:n]
cs_true = [scv(conditional_time(truth, k))  for k in 1:n]
ll(d, data) = sum(log(pdf(d, t, k)) for (t, k) in data)

function fit_em(data, init)
    PTDF._maph_em(Vector(initial_prob(init)), Matrix(subgenerator(init)),
                  Matrix(exit_rate_matrix(init)), data;
                  maxiter = 5000, tol = 1e-7)
end
refof(data) = (c = zeros(Int, n); for (_, k) in data; c[k] += 1; end; argmax(c))

grid = collect(range(0.01, 6.0; length = 120))
iae(d) = sum(abs(cdf(d, t, k) - cdf(truth, t, k)) for t in grid, k in 1:n) / length(grid)

Ls   = [200, 500, 1000, 2000, 5000, 10000, 20000]
reps = 12

open(joinpath(@__DIR__, "verify_scaling.csv"), "w") do io
    println(io, "L,pi_err,pi_se,cmean_re,cmean_se,cscv_re,cscv_se,iae,iae_se,dll")
    for L in Ls
        per = [Float64[] for _ in 1:5]
        for r in 1:reps
            data = rand(StableRNG(3000L + r), truth, L)
            res  = fit_em(data, PTDF.maph_moment_init(m, data))
            f    = MAPHDist(res.α, res.T, res.D)
            cm = [mean(conditional_time(f, k)) for k in 1:n]
            cs = [scv(conditional_time(f, k))  for k in 1:n]
            push!(per[1], maximum(abs.(marginal_absorption(f) .- π_true)))
            push!(per[2], maximum(abs.(cm .- cm_true) ./ cm_true))
            push!(per[3], maximum(abs.(cs .- cs_true) ./ cs_true))
            push!(per[4], iae(f))
            push!(per[5], (ll(f, data) - ll(truth, data)) / L)
        end
        se(v) = std(v) / sqrt(length(v))
        @printf(io, "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.7f\n", L,
                mean(per[1]), se(per[1]), mean(per[2]), se(per[2]),
                mean(per[3]), se(per[3]), mean(per[4]), se(per[4]), mean(per[5]))
        @printf("L=%-6d pi=%.4f cmean=%.4f cscv=%.4f iae=%.4f dll=%.5f\n", L,
                mean(per[1]), mean(per[2]), mean(per[3]), mean(per[4]), mean(per[5]))
        flush(io)
    end
end
println("wrote verify_scaling.csv")

# Fitted log-log slopes: a consistent, unbiased estimator should give about -1/2.
using DelimitedFiles
d = readdlm(joinpath(@__DIR__, "verify_scaling.csv"), ','; skipstart = 1)
lx = log.(d[:, 1])
for (j, nm) in [(2, "pi_err"), (4, "cmean_re"), (6, "cscv_re"), (8, "iae")]
    ly = log.(d[:, j])
    b  = (length(lx) * sum(lx .* ly) - sum(lx) * sum(ly)) /
         (length(lx) * sum(lx .^ 2) - sum(lx)^2)
    @printf("slope %-10s = %+.3f\n", nm, b)
end
