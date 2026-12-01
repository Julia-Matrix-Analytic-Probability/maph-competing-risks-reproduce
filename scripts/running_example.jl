# Running MAPH_{4,3} example used in Section 2 (Example "A running MAPH_{4,3}
# model", Figure fig:running-subdist) and Appendix C (the worked moment-init
# example, Section C "A worked example"). Produces:
#   * the truth's marginal/conditional summaries quoted in the Section 2 Example;
#   * sec2data.csv: true sub-distribution functions F(u,k) and sub-densities
#     f(u,k) on a grid, the coordinates of Figure fig:running-subdist (whose
#     F curves coincide with the "true" curves of Figure fig:verif-cdf);
#   * the m=5 moment-based initialization matrices and the intermediate
#     construction quantities discussed in Appendix C.
using PhaseTypeDistributions, PhaseTypeDistributionsFitting
using Distributions, StableRNGs, Statistics, LinearAlgebra, Printf
const PTDF = PhaseTypeDistributionsFitting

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

println("== Section 2 Example: truth summaries ==")
println("pi       = ", round.(marginal_absorption(truth), digits = 3))
println("condmean  = ", round.([mean(conditional_time(truth, k)) for k in 1:n], digits = 3))
println("condSCV   = ", round.([scv(conditional_time(truth, k)) for k in 1:n], digits = 3))

# Figure fig:running-subdist coordinates: true F and f on 0..4.
open(joinpath(@__DIR__, "sec2data.csv"), "w") do io
    println(io, "u,F1,F2,F3,f1,f2,f3")
    for u in range(0.0, 4.0; length = 21)
        @printf(io, "%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", u,
                cdf(truth, u, 1), cdf(truth, u, 2), cdf(truth, u, 3),
                pdf(truth, u, 1), pdf(truth, u, 2), pdf(truth, u, 3))
    end
end
println("wrote sec2data.csv")

# Appendix C worked example: moment-based initialization at m=5.
m = 5
L = 5000
data = rand(StableRNG(2718), truth, L)
for k in 1:n
    ts = [t for (t, kk) in data if kk == k]
    @printf("cause %d: pihat=%.3f muhat=%.3f scvhat=%.3f\n",
            k, length(ts) / L, mean(ts), var(ts) / mean(ts)^2)
end
init = PTDF.maph_moment_init(m, data)
A = Vector(initial_prob(init)); Ti = Matrix(subgenerator(init)); Di = Matrix(exit_rate_matrix(init))
println("alpha = ", round.(A, digits = 3))
println("T ="); for i in 1:m; println("  ", join([@sprintf("%9.2f", Ti[i, j]) for j in 1:m], " ")); end
println("D ="); for i in 1:m; println("  ", join([@sprintf("%9.2f", Di[i, j]) for j in 1:n], " ")); end
d = MAPHDist(A, Ti, Di)
println("init pi       = ", round.(marginal_absorption(d), digits = 3))
println("init condmean = ", round.([mean(conditional_time(d, k)) for k in 1:n], digits = 3))
println("init condSCV  = ", round.([scv(conditional_time(d, k)) for k in 1:n], digits = 3))
