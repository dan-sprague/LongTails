# DESeq2 dispersion engine: in-place linear algebra, posterior/gradient, full pipeline.
using LongTails, Test, Random, LinearAlgebra, Statistics
const LT = LongTails

@testset "In-place linear algebra vs LinearAlgebra" begin
    rng = MersenneTwister(123)
    for p in (2, 5, 12)
        for _ in 1:50
            M = randn(rng, p, p); A = M * M' + p * I
            B = randn(rng, p, p); b = randn(rng, p)
            L = zeros(p, p)
            @test LT._chol_logdet!(L, Matrix(A), p) ≈ logdet(A) atol=1e-8 rtol=1e-9
            v1 = zeros(p); v2 = zeros(p)
            @test LT._trace_Ainv_B!(L, B, v1, v2, p) ≈ tr(inv(A) * B) atol=1e-8 rtol=1e-9
            x = zeros(p); LT._chol_solve!(x, L, b, v1, p)
            @test x ≈ A \ b atol=1e-8 rtol=1e-9
        end
    end
    # non-PD matrix → NaN logdet (graceful)
    @test isnan(LT._chol_logdet!(zeros(2, 2), [1.0 2.0; 2.0 1.0], 2))
end

@testset "Log-posterior gradient (finite diff + naive reference)" begin
    rng = MersenneTwister(7)
    n, p = 14, 3
    X = hcat(ones(n), randn(rng, n), repeat([0.0, 1.0], 7))
    y = Float64.(rand(rng, 2:300, n))
    μ = abs.(randn(rng, n)) .* 60 .+ 5
    s = LT.DispScratch(n, p)
    m0, s2 = log(0.3), 0.5

    # naive references built from det/inv
    function lp_ref(la, up)
        α = exp(la); ai = 1 / α
        ll = sum(LT._loggamma(y[i] + ai) - LT._loggamma(ai) - y[i] * log(μ[i] + ai) - ai * log1p(μ[i] * α) for i in 1:n)
        W = Diagonal([1 / (1 / μ[i] + α) for i in 1:n])
        ll - 0.5 * log(det(X' * W * X)) + (up ? -0.5 * (la - m0)^2 / s2 : 0.0)
    end

    for up in (false, true), la in range(log(0.005), log(8.0), length=30)
        g = LT._dlog_posterior(la, y, μ, X, s; usePrior=up, log_α_prior_mean=m0, log_α_prior_sigmasq=s2)
        h = 1e-6
        fp = LT._log_posterior(la + h, y, μ, X, s; usePrior=up, log_α_prior_mean=m0, log_α_prior_sigmasq=s2)
        fm = LT._log_posterior(la - h, y, μ, X, s; usePrior=up, log_α_prior_mean=m0, log_α_prior_sigmasq=s2)
        @test g ≈ (fp - fm) / (2h) atol=1e-4
        @test LT._log_posterior(la, y, μ, X, s; usePrior=up, log_α_prior_mean=m0, log_α_prior_sigmasq=s2) ≈ lp_ref(la, up) atol=1e-9
    end
end

@testset "Hot path is allocation-free" begin
    n, p = 12, 3
    X = hcat(ones(n), randn(n), repeat([0.0, 1.0], 6))
    y = Float64.(rand(2:200, n)); μ = fill(40.0, n); sf = ones(n)
    s = LT.DispScratch(n, p)
    LT._log_posterior(log(0.5), y, μ, X, s); LT._dlog_posterior(log(0.5), y, μ, X, s)
    LT._fit_mu!(y, X, sf, 0.5, s); LT.fit_dispersion_gene(y, X, sf, 0.5, s)
    @test (@allocated LT._log_posterior(log(0.5), y, μ, X, s)) <= 64
    @test (@allocated LT._dlog_posterior(log(0.5), y, μ, X, s)) <= 64
    @test (@allocated LT._fit_mu!(y, X, sf, 0.5, s)) == 0
    @test (@allocated LT.fit_dispersion_gene(y, X, sf, 0.5, s)) <= 64
end

# Simulate a count matrix with a known mean-dispersion trend and scatter.
function _sim_counts(rng; n_genes=400, n=12, a0=0.05, a1=1.0, dispSD=0.4)
    X = hcat(ones(n), repeat([0.0, 1.0], inner=n ÷ 2))
    sf = ones(n)
    K = zeros(Float64, n_genes, n)
    true_α = zeros(n_genes); bm = zeros(n_genes)
    for j in 1:n_genes
        base = 10.0^(1.0 + 2.0 * rand(rng))            # 10 … 1000
        α = (a0 + a1 / base) * exp(randn(rng) * dispSD)
        true_α[j] = α; bm[j] = base
        for i in 1:n
            K[j, i] = Float64(LT.rand_negbin(rng, base * exp(X[i, 2] * 0.2 * randn(rng)), α))
        end
    end
    return permutedims(K), X, sf, true_α, bm   # samples × genes
end

@testset "Trend fit recovers a0, a1" begin
    rng = MersenneTwister(11)
    Ksg, X, sf, _, _ = _sim_counts(rng; n_genes=1500, dispSD=0.25)
    res = estimate_dispersions(Ksg, X, sf)
    @test res.a0 > 0 && res.a1 > 0
    @test isapprox(res.a0, 0.05; atol=0.04)   # ballpark — trend is noisy
    @test isapprox(res.a1, 1.0; rtol=0.6)
end

@testset "Full pipeline: validity, shrinkage, prior variance" begin
    rng = MersenneTwister(789)
    # many samples/gene so the gene-wise MLE is precise enough to track the truth
    # (with few replicates the MLE is sampling-noise dominated — that's why DESeq2 shrinks)
    Ksg, X, sf, true_α, _ = _sim_counts(rng; n_genes=600, n=48)
    res = estimate_dispersions(Ksg, X, sf)
    n_genes = length(res.α_final)

    @test all(isfinite, res.α_final) && all(res.α_final .> 0)
    @test length(res.α_final) == n_genes
    # recovers the true dispersion (correlation on log scale)
    @test cor(log.(res.α_mle), log.(true_α)) > 0.7

    # MAP shrinks toward the trend for the majority of genes
    closer = count(1:n_genes) do j
        tr = LT.dispersion_trend(res.baseMeans[j], res.a0, res.a1)
        abs(log(res.α_map[j]) - log(tr)) < abs(log(res.α_mle[j]) - log(tr))
    end
    @test closer / n_genes > 0.6

    # prior variance = max(varLogDispEsts - trigamma((m-p)/2), 0.25)
    m, p = size(X, 1), size(X, 2)
    expected = max(res.varLogDispEsts - LT._trigamma((m - p) / 2), 0.25)
    @test res.σ²_prior ≈ expected atol=1e-10
    @test res.σ²_prior >= 0.25
end

@testset "Outliers flagged one-sided above the trend" begin
    rng = MersenneTwister(321)
    Ksg, X, sf, _, _ = _sim_counts(rng; n_genes=300)
    res = estimate_dispersions(Ksg, X, sf)
    cutoff = 2.0 * sqrt(res.varLogDispEsts)
    for j in eachindex(res.outliers)
        tr = LT.dispersion_trend(res.baseMeans[j], res.a0, res.a1)
        above = log(res.α_mle[j]) - log(tr) > cutoff
        @test res.outliers[j] == above
        # outliers keep the gene-wise estimate
        res.outliers[j] && @test res.α_final[j] == res.α_mle[j]
    end
end

@testset "glmGamPoi fast-dispersion path" begin
    rng = MersenneTwister(77)
    Ksg, X, sf, true_α, _ = _sim_counts(rng; n_genes=800, n=24, dispSD=0.4)
    gp = estimate_dispersions(Ksg, X, sf; fitType=:glmgampoi)
    pr = estimate_dispersions(Ksg, X, sf; fitType=:parametric)
    @test all(isfinite, gp.α_final) && all(gp.α_final .> 0)
    @test cor(log.(gp.α_final), log.(pr.α_final)) > 0.9      # agrees with the parametric path
    @test_throws ErrorException estimate_dispersions(Ksg, X, sf; fitType=:bogus)
end

@testset "Determinism" begin
    rng1 = MersenneTwister(99); Ksg, X, sf, _, _ = _sim_counts(rng1; n_genes=200)
    r1 = estimate_dispersions(Ksg, X, sf)
    r2 = estimate_dispersions(Ksg, X, sf)
    @test r1.α_final == r2.α_final
    @test r1.a0 == r2.a0 && r1.a1 == r2.a1
end
