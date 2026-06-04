# Core primitives: special functions, NB sampling, L-BFGS, size factors, MoM.
using LongTails, Test, Random
using SpecialFunctions: loggamma, digamma, trigamma

@testset "Special functions accuracy" begin
    test_vals = [0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 3.7, 5.0, 7.0, 10.0, 50.0, 100.0, 1000.0, 0.001]
    for x in test_vals
        @test LongTails._loggamma(x) ≈ loggamma(x) atol=1e-10 rtol=1e-10
        @test LongTails._digamma(x) ≈ digamma(x) atol=1e-8 rtol=1e-8
        @test LongTails._trigamma(x) ≈ trigamma(x) atol=1e-8 rtol=1e-8
    end
    for k in 1:20
        @test LongTails._loggamma(Float64(k)) ≈ loggamma(Float64(k)) atol=1e-12
    end
end

@testset "p-value helpers" begin
    # two-sided normal: p(0)=1, p(1.96)≈0.05, symmetric
    @test LongTails._normal_2sided_p(0.0) ≈ 1.0 atol=1e-12
    @test LongTails._normal_2sided_p(1.959964) ≈ 0.05 atol=1e-5
    @test LongTails._normal_2sided_p(-3.0) ≈ LongTails._normal_2sided_p(3.0)
    # chi-squared upper tail: χ²(1) at 3.841 ≈ 0.05; monotone decreasing
    @test LongTails._chisq_ccdf(3.8415, 1) ≈ 0.05 atol=1e-4
    @test LongTails._chisq_ccdf(0.0, 2) ≈ 1.0
    @test LongTails._chisq_ccdf(10.0, 2) < LongTails._chisq_ccdf(2.0, 2)
end

@testset "NegBin sampling" begin
    rng = MersenneTwister(42)
    n = 100_000; μ, α = 50.0, 0.5
    samples = [LongTails.rand_negbin(rng, μ, α) for _ in 1:n]
    m = sum(samples) / n
    v = sum((s - m)^2 for s in samples) / (n - 1)
    @test abs(m - μ) / μ < 0.02
    @test abs(v - (μ + α * μ^2)) / (μ + α * μ^2) < 0.05
end

@testset "L-BFGS optimizer" begin
    function rosenbrock_fg!(g, x)
        f = (1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2
        if g !== nothing
            g[1] = -2.0 * (1.0 - x[1]) - 400.0 * x[1] * (x[2] - x[1]^2)
            g[2] = 200.0 * (x[2] - x[1]^2)
        end
        return f
    end
    ws = LBFGSWorkspace(2, 5); x = [-1.0, 1.0]
    f, _ = lbfgs!(rosenbrock_fg!, x, ws; maxiter=200, gtol=1e-6)
    @test abs(x[1] - 1.0) < 1e-4 && abs(x[2] - 1.0) < 1e-4 && f < 1e-8
end

@testset "Size factors (median-of-ratios)" begin
    rng = MersenneTwister(123)
    n_samples, n_genes = 6, 1000
    true_sf = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
    true_sf ./= exp(sum(log, true_sf) / n_samples)
    K = zeros(Int, n_samples, n_genes)
    for j in 1:n_genes
        base = rand(rng, 10:500)
        for i in 1:n_samples
            K[i, j] = max(1, round(Int, base * true_sf[i] + randn(rng) * sqrt(base)))
        end
    end
    # default returns raw factors; `stabilize=true` matches the geomean-1 convention
    sf = estimate_size_factors(K; stabilize=true)
    for i in 1:n_samples
        @test abs(sf[i] - true_sf[i]) / true_sf[i] < 0.15
    end
    @test exp(sum(log, sf) / n_samples) ≈ 1.0 atol=1e-10
    # default (unstabilized) differs from stabilized only by a constant factor
    raw = estimate_size_factors(K)
    ratios = raw ./ sf
    @test all(r -> abs(r - ratios[1]) < 1e-10, ratios)
end

@testset "Dispersion MoM" begin
    rng = MersenneTwister(456)
    n_samples, n_genes = 12, 500
    sf = ones(n_samples)
    K = zeros(Int, n_samples, n_genes)
    for j in 1:n_genes
        μ = 100.0 + rand(rng) * 900.0
        for i in 1:n_samples
            K[i, j] = LongTails.rand_negbin(rng, μ, 0.1)
        end
    end
    @test 0.05 < sum(dispersion_mom(K, sf)) / n_genes < 0.3
end
