using PhaseTypeDistributionsFitting, PhaseTypeDistributions
using Distributions, StableRNGs, Statistics, LinearAlgebra, Printf
const PTDF = PhaseTypeDistributionsFitting

# Second verification example: the sparse MAPH_{4,3} of Figure 1 of the paper —
# nearest-neighbour backbone s_i <-> s_{i+1}, feedback λ41, absorption out of
# selected states (μ11, μ22, μ32, μ33, μ43).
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

π_true = marginal_absorption(truth)
cm_true = [mean(conditional_time(truth,k)) for k in 1:n]
cs_true = [scv(conditional_time(truth,k))  for k in 1:n]
ll(d,data) = sum(log(pdf(d,t,k)) for (t,k) in data)

function fit_em(data, init)
    res = PTDF._maph_em(Vector(initial_prob(init)), Matrix(subgenerator(init)),
                        Matrix(exit_rate_matrix(init)), data; maxiter=5000, tol = 1e-5)
    return res
end

grid = collect(range(0.01, 6.0; length=120))
iae(d) = sum(abs(cdf(d,t,k)-cdf(truth,t,k)) for t in grid, k in 1:n)/length(grid)

println("# TRUTH pi=$(round.(π_true,digits=4)) condmean=$(round.(cm_true,digits=4)) condscv=$(round.(cs_true,digits=4))")
println("\n## (A) Recovery vs L  (moment init, 12 reps)")
@printf("%-6s %-9s %-11s %-10s %-10s %-9s\n","L","pi_err","cmean_re","cscv_re","subcdfIAE","dLL/L")
Ls=[200,500,1000,2000,5000]; reps=12
for L in Ls
    a=zeros(5)
    for r in 1:reps
        data=rand(StableRNG(3000L+r),truth,L)
        res=fit_em(data, PTDF.maph_moment_init(m,data))
        f=MAPHDist(res.α,res.T,res.D)
        cm=[mean(conditional_time(f,k)) for k in 1:n]; cs=[scv(conditional_time(f,k)) for k in 1:n]
        a.+=[maximum(abs.(marginal_absorption(f).-π_true)),
             maximum(abs.(cm.-cm_true)./cm_true), maximum(abs.(cs.-cs_true)./cs_true),
             iae(f), (ll(f,data)-ll(truth,data))/L]
    end
    a./=reps
    @printf("%-6d %-9.4f %-11.4f %-10.4f %-10.4f %-9.5f\n",L,a...)
end

# Figure data: true vs fitted sub-cdf at one representative L=5000 dataset.
data=rand(StableRNG(199),truth,5000)
res=fit_em(data, PTDF.maph_simplified_init(m,data)); f=MAPHDist(res.α,res.T,res.D)
println("\n## FIGDATA  fit: converged=$(res.converged) iters=$(res.iterations) dLL/L=$(round((ll(f,data)-ll(truth,data))/5000,digits=5))")
open(joinpath(@__DIR__, "figdata2.csv"),"w") do io
    println(io,"t,F1_true,F1_fit,F2_true,F2_fit,F3_true,F3_fit")
    for t in range(0.0,4.0;length=21)
        @printf(io,"%.4f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",t,
                cdf(truth,t,1),cdf(f,t,1),cdf(truth,t,2),cdf(f,t,2),cdf(truth,t,3),cdf(f,t,3))
    end
end
println("wrote figdata2.csv")
