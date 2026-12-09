# Phase-order sweep for the running MAPH_{4,3} example (Table 3 of the paper).
# Refits a single L=5000 sample at orders m = 2..7, from the moment-based and
# from the simplified initialization, and reports, per m and start: number of free parameters,
# per-observation log-likelihood, its gap to the truth, the sub-distribution
# IAE against the truth, the iteration count, and the log-likelihood gain over
# the last 1,000 iterations. Writes msweep.csv. See verify2.jl for the
# ground-truth definition.
using PhaseTypeDistributions, PhaseTypeDistributionsFitting
using Distributions, StableRNGs, Statistics, LinearAlgebra, Printf
const PTDF = PhaseTypeDistributionsFitting

# The sparse MAPH_{4,3} ground truth of Figure 1 / eq:verif-truth.
T = [-3.0 1.0 0.0 0.0;
      0.5 -3.0 1.5 0.0;
      0.0 0.5 -3.0 1.0;
      1.0 0.0 0.5 -3.5]
D = [2.0 0.0 0.0;
     0.0 1.0 0.0;
     0.0 0.5 1.0;
     0.0 0.0 2.0]
truth = MAPHDist([0.4, 0.3, 0.2, 0.1], T, D)
n = 3

L = 5000
data = rand(StableRNG(199), truth, L)
ll(d) = sum(log(pdf(d, t, k)) for (t, k) in data)
lltruth = ll(truth)
grid = collect(range(0.01, 6.0; length = 120))
iae(d) = sum(abs(cdf(d, t, k) - cdf(truth, t, k)) for t in grid, k in 1:n) / length(grid)

@printf("truth per-obs LL = %.5f\n", lltruth / L)
inits = [("moment", PTDF.maph_moment_init), ("simplified", PTDF.maph_simplified_init)]
open(joinpath(@__DIR__, "msweep.csv"), "w") do io
    println(io, "m,init,npar,perobs_loglik,gap_per_obs,sub_iae,iterations,converged,monotone,gain_last1000")
    for m in 2:7, (name, initf) in inits
        init = initf(m, data)
        res = PTDF._maph_em(Vector(initial_prob(init)), Matrix(subgenerator(init)),
                            Matrix(exit_rate_matrix(init)), data;
                            maxiter = 5000, tol = 1e-5)
        f = MAPHDist(res.α, res.T, res.D)
        k = (m - 1) + m * (m - 1) + m * n
        llf = ll(f)
        mono = all(diff(res.loglik) .>= -1e-8)
        h = res.loglik
        gain = h[end] - h[max(1, length(h) - 1000)]   # log-likelihood gain over the last 1,000 iterations
        @printf(io, "%d,%s,%d,%.4f,%.2e,%.4f,%d,%s,%s,%.2e\n",
                m, name, k, llf / L, (llf - lltruth) / L, iae(f), res.iterations, res.converged, mono, gain)
        @printf("m=%d %-10s npar=%d perobsLL=%.4f gap=%.2e IAE=%.4f iters=%d conv=%s mono=%s gain1000=%.2e\n",
                m, name, k, llf / L, (llf - lltruth) / L, iae(f), res.iterations, res.converged, mono, gain)
        flush(io); flush(stdout)
    end
end
