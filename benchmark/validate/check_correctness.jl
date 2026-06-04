#!/usr/bin/env julia
# Independent correctness checks for the optimized dispersion code.
#
#   1. Hand-rolled in-place linear algebra vs LinearAlgebra (logdet, tr(A⁻¹B), solve).
#   2. Analytic gradient _dlog_posterior vs central finite-difference of _log_posterior
#      (validates the Cox-Reid gradient + the trace math end-to-end).
#   3. Optimized _log_posterior / _dlog_posterior vs a naive reference built from
#      det/inv (validates the inlined X'WX accumulation has no indexing bug).
#   4. Distribution of disagreement vs DESeq2 on the `big` scenario.
#
# Usage: julia --project=. benchmark/validate/check_correctness.jl

using LongTails, LinearAlgebra, Random, Printf, DelimitedFiles, Statistics
const LT = LongTails

pass(name, err, tol) = @printf("  %-44s max err = %.2e   %s\n", name, err, err < tol ? "OK" : "*** FAIL ***")

# ---------------------------------------------------------------------------
println("[1] in-place linear algebra vs LinearAlgebra (200 random SPD matrices each)")
Random.seed!(123)
for p in (2, 5, 12)
    eld = etr = esol = 0.0
    for _ in 1:200
        M = randn(p, p); A = M * M' + p * I   # SPD
        B = randn(p, p); b = randn(p)
        L = zeros(p, p)
        ld = LT._chol_logdet!(L, Matrix(A), p)
        eld = max(eld, abs(ld - logdet(A)))
        v1 = zeros(p); v2 = zeros(p)
        etr = max(etr, abs(LT._trace_Ainv_B!(L, B, v1, v2, p) - tr(inv(A) * B)))
        x = zeros(p)
        LT._chol_solve!(x, L, b, v1, p)
        esol = max(esol, maximum(abs.(x - A \ b)))
    end
    pass("p=$p  logdet",            eld,  1e-9)
    pass("p=$p  tr(A⁻¹B)",          etr,  1e-9)
    pass("p=$p  solve A\\b",         esol, 1e-9)
end

# ---------------------------------------------------------------------------
println("\n[2] analytic gradient vs central finite-difference of the log-posterior")
Random.seed!(7)
n = 14; p = 3
X = hcat(ones(n), randn(n), repeat([0.0, 1.0], 7))
y = Float64.(rand(2:300, n))
μ = abs.(randn(n)) .* 60 .+ 5
s = LT.DispScratch(n, p)
m0, s2 = log(0.3), 0.5
for usePrior in (false, true)
    emax = 0.0
    for la in range(log(0.005), log(8.0), length = 40)
        g = LT._dlog_posterior(la, y, μ, X, s; usePrior, log_α_prior_mean = m0, log_α_prior_sigmasq = s2)
        h = 1e-6
        fp = LT._log_posterior(la + h, y, μ, X, s; usePrior, log_α_prior_mean = m0, log_α_prior_sigmasq = s2)
        fm = LT._log_posterior(la - h, y, μ, X, s; usePrior, log_α_prior_mean = m0, log_α_prior_sigmasq = s2)
        emax = max(emax, abs(g - (fp - fm) / (2h)))
    end
    pass("d/d(logα) vs finite-diff (usePrior=$usePrior)", emax, 1e-5)
end

# ---------------------------------------------------------------------------
println("\n[3] optimized posterior/gradient vs naive det/inv reference")
function logpost_ref(la, y, μ, X; usePrior, m0, s2)
    α = exp(la); ai = 1 / α; n = length(y)
    ll = sum(LT._loggamma(y[i] + ai) - LT._loggamma(ai) - y[i] * log(μ[i] + ai) - ai * log1p(μ[i] * α) for i in 1:n)
    W = Diagonal([1 / (1 / μ[i] + α) for i in 1:n])
    cr = -0.5 * log(det(X' * W * X))
    ll + cr + (usePrior ? -0.5 * (la - m0)^2 / s2 : 0.0)
end
function dlogpost_ref(la, y, μ, X; usePrior, m0, s2)
    α = exp(la); ai = 1 / α; ai2 = ai * ai; n = length(y)
    dll = ai2 * sum(LT._digamma(ai) + log1p(μ[i] * α) - μ[i] * α / (1 + μ[i] * α) -
                    LT._digamma(y[i] + ai) + y[i] / (μ[i] + ai) for i in 1:n)
    W = Diagonal([1 / (1 / μ[i] + α) for i in 1:n])
    dW = Diagonal([-1 / (1 / μ[i] + α)^2 for i in 1:n])
    cr = -0.5 * tr(inv(X' * W * X) * (X' * dW * X))
    (dll + cr) * α + (usePrior ? -(la - m0) / s2 : 0.0)
end
let las = range(log(0.005), log(8.0), length = 40)
    elp = maximum(abs(LT._log_posterior(la, y, μ, X, s; usePrior, log_α_prior_mean = m0, log_α_prior_sigmasq = s2) -
                      logpost_ref(la, y, μ, X; usePrior, m0, s2))
                  for usePrior in (false, true), la in las)
    edlp = maximum(abs(LT._dlog_posterior(la, y, μ, X, s; usePrior, log_α_prior_mean = m0, log_α_prior_sigmasq = s2) -
                       dlogpost_ref(la, y, μ, X; usePrior, m0, s2))
                   for usePrior in (false, true), la in las)
    pass("_log_posterior  vs reference", elp, 1e-9)
    pass("_dlog_posterior vs reference", edlp, 1e-9)
end

# ---------------------------------------------------------------------------
println("\n[4] disagreement distribution vs DESeq2 (big scenario)")
d = joinpath(@__DIR__, "big")
if isdir(d)
    rc(p) = (x = readdlm(p, ',', Any, '\n'; header = true); x[1])
    craw = rc(joinpath(d, "counts.csv"))
    K = permutedims(Float64.(craw[:, 2:end]))
    X2 = Float64.(rc(joinpath(d, "model_matrix.csv")))
    sf = Float64.(rc(joinpath(d, "size_factors.csv"))[:, 2])
    draw = rc(joinpath(d, "deseq2_disp.csv")); dh = vec(string.(readdlm(joinpath(d, "deseq2_disp.csv"), ',', Any, '\n'; header = true)[2]))
    col(nm) = Float64.(draw[:, findfirst(==(nm), dh)])
    d_final = col("dispersion"); d_bm = col("baseMean"); d_ge = col("dispGeneEst")
    res = estimate_dispersions(K, X2, sf)
    Δ = abs.(log.(res.α_final) .- log.(d_final))
    for t in (0.001, 0.01, 0.05, 0.10, 0.25)
        @printf("  within %.0f%%: %.3f%%   (%d genes exceed)\n", t * 100, 100 * mean(Δ .< t), sum(Δ .>= t))
    end
    # characterize the worst genes
    ord = sortperm(Δ; rev = true)[1:8]
    println("  worst 8 genes:  Δlog    baseMean   DESeqGeneEst  DESeqFinal   LTfinal")
    for j in ord
        @printf("                 %.3f  %9.1f  %11.4g  %10.4g  %10.4g\n",
                Δ[j], d_bm[j], d_ge[j], d_final[j], res.α_final[j])
    end
else
    println("  (run `Rscript benchmark/validate/run_deseq2_validate.R big` first)")
end
