using LongTails
using Test
using Random

# We need ForwardDiff for gradient verification but it's test-only
using Pkg
Pkg.add("ForwardDiff"; io=devnull)
Pkg.add("SpecialFunctions"; io=devnull)
using ForwardDiff
using SpecialFunctions: loggamma, digamma, trigamma

@testset "LongTails" begin

    # =================================================================
    @testset "Special functions accuracy" begin
        # Test loggamma against SpecialFunctions
        test_vals = [0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 3.7, 5.0, 7.0,
                     10.0, 50.0, 100.0, 1000.0, 0.001]
        for x in test_vals
            @test LongTails._loggamma(x) ≈ loggamma(x) atol=1e-10 rtol=1e-10
        end

        # Test digamma
        for x in test_vals
            @test LongTails._digamma(x) ≈ digamma(x) atol=1e-8 rtol=1e-8
        end

        # Test trigamma
        for x in test_vals
            @test LongTails._trigamma(x) ≈ trigamma(x) atol=1e-8 rtol=1e-8
        end

        # Integer arguments (common for loggamma(k+1) = log(k!))
        for k in 1:20
            @test LongTails._loggamma(Float64(k)) ≈ loggamma(Float64(k)) atol=1e-12
        end
    end

    # =================================================================
    @testset "NegBin sampling" begin
        rng = MersenneTwister(42)
        n = 100_000
        μ, α = 50.0, 0.5

        samples = [LongTails.rand_negbin(rng, μ, α) for _ in 1:n]
        sample_mean = sum(samples) / n
        sample_var = sum((s - sample_mean)^2 for s in samples) / (n - 1)

        # Check moments: E[X] = μ, Var(X) = μ + α·μ²
        @test abs(sample_mean - μ) / μ < 0.02
        expected_var = μ + α * μ^2
        @test abs(sample_var - expected_var) / expected_var < 0.05
    end

    # =================================================================
    @testset "L-BFGS optimizer" begin
        # Rosenbrock function
        function rosenbrock_fg!(g, x)
            f = (1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2
            if g !== nothing
                g[1] = -2.0 * (1.0 - x[1]) - 400.0 * x[1] * (x[2] - x[1]^2)
                g[2] = 200.0 * (x[2] - x[1]^2)
            end
            return f
        end

        ws = LBFGSWorkspace(2, 5)
        x = [-1.0, 1.0]
        f, iters = lbfgs!(rosenbrock_fg!, x, ws; maxiter=200, gtol=1e-6)
        @test abs(x[1] - 1.0) < 1e-4
        @test abs(x[2] - 1.0) < 1e-4
        @test f < 1e-8

        # Quadratic (should converge in 1 step for exact Hessian)
        function quad_fg!(g, x)
            f = 0.5 * (x[1]^2 + 4.0 * x[2]^2)
            if g !== nothing
                g[1] = x[1]
                g[2] = 4.0 * x[2]
            end
            return f
        end
        ws2 = LBFGSWorkspace(2, 5)
        x2 = [3.0, -2.0]
        f2, _ = lbfgs!(quad_fg!, x2, ws2; maxiter=50, gtol=1e-10)
        @test abs(x2[1]) < 1e-8
        @test abs(x2[2]) < 1e-8
    end

    # =================================================================
    @testset "Size factors" begin
        rng = MersenneTwister(123)
        # Simulate counts with known size factors
        n_samples, n_genes = 6, 1000
        true_sf = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
        true_sf ./= exp(sum(log, true_sf) / n_samples)  # normalize

        K = zeros(Int, n_samples, n_genes)
        for j in 1:n_genes
            base = rand(rng, 10:500)
            for i in 1:n_samples
                K[i, j] = max(1, round(Int, base * true_sf[i] + randn(rng) * sqrt(base)))
            end
        end

        sf = estimate_size_factors(K)
        # Should recover true size factors approximately
        for i in 1:n_samples
            @test abs(sf[i] - true_sf[i]) / true_sf[i] < 0.15
        end
        # Geometric mean should be 1
        geo = exp(sum(log, sf) / n_samples)
        @test abs(geo - 1.0) < 1e-10
    end

    # =================================================================
    @testset "Dispersion MoM" begin
        rng = MersenneTwister(456)
        n_samples, n_genes = 12, 500
        sf = ones(n_samples)
        K = zeros(Int, n_samples, n_genes)
        true_α = 0.1

        for j in 1:n_genes
            μ = 100.0 + rand(rng) * 900.0
            for i in 1:n_samples
                K[i, j] = LongTails.rand_negbin(rng, μ, true_α)
            end
        end

        α_mom = dispersion_mom(K, sf)
        mean_α = sum(α_mom) / n_genes
        # MoM should be in the right ballpark
        @test 0.05 < mean_α < 0.3
    end

    # =================================================================
    @testset "Causal sigmoid gradient (ForwardDiff verification)" begin
        rng = MersenneTwister(42)

        configs = [
            (P=1, K=1, label="1 covariate, 1 component"),
            (P=3, K=2, label="3 covariates, 2 components"),
        ]

        for cfg in configs
            @testset "$(cfg.label)" begin
                P, K = cfg.P, cfg.K
                n_samples = 36
                n_params = LongTails.param_length(P, K)

                X = randn(rng, n_samples, P)
                X[:, 1] .= 1.0
                log_doses = repeat(log2.([1, 501, 2001, 8001, 32001, 128001]), inner=6)
                sf = exp.(randn(rng, n_samples) .* 0.1)
                sf ./= exp(sum(log, sf) / n_samples)
                phi = 5.0

                hypers_all = zeros(K, 4)
                for k in 1:K
                    hypers_all[k, :] = [log2(8001), 0.5, 0.0, 0.3]
                end

                active_masks = BitVector[]
                for k in 1:K
                    if k == 1
                        push!(active_masks, trues(n_samples))
                    else
                        mask = falses(n_samples)
                        mask[1:div(n_samples, 2)] .= true
                        push!(active_masks, mask)
                    end
                end

                params = randn(rng, n_params) .* 0.5
                params[1] = 5.0

                # Generate counts
                counts = Float64[]
                for i in 1:n_samples
                    log_mu = 0.0
                    for p in 1:P
                        log_mu += X[i, p] * params[p]
                    end
                    for k in 1:K
                        active_masks[k][i] || continue
                        off = LongTails.component_offset(P, k)
                        emax = params[off + 1]
                        z_ec50 = params[off + 2]
                        z_hill = params[off + 3]
                        logec50 = hypers_all[k, 1] + hypers_all[k, 2] * z_ec50
                        hill = exp(hypers_all[k, 3] + hypers_all[k, 4] * z_hill)
                        frac = 1.0 / (1.0 + exp(-hill * (log_doses[i] - logec50)))
                        log_mu += emax * frac
                    end
                    mu = exp(log_mu) * sf[i]
                    push!(counts, Float64(max(round(mu + randn(rng) * sqrt(mu)), 0.0)))
                end

                # ForwardDiff gradient
                fd_grad = ForwardDiff.gradient(
                    p -> LongTails.gene_neglogpost(p, counts, X, log_doses, sf, phi,
                                                   hypers_all, active_masks),
                    params
                )

                # Analytical gradient
                G_anal = zeros(n_params)
                LongTails.gene_neglogpost_fg!(nothing, G_anal, params, counts, X,
                                              log_doses, sf, phi, hypers_all, active_masks)

                # Objectives match
                fd_obj = LongTails.gene_neglogpost(params, counts, X, log_doses, sf, phi,
                                                   hypers_all, active_masks)
                anal_obj = LongTails.gene_neglogpost_fg!(true, nothing, params, counts, X,
                                                         log_doses, sf, phi, hypers_all,
                                                         active_masks)
                @test anal_obj ≈ fd_obj atol=1e-10

                # Gradients match
                for j in 1:n_params
                    @test G_anal[j] ≈ fd_grad[j] atol=1e-6 rtol=1e-6
                end
            end
        end
    end

    # =================================================================
    @testset "Full dispersion pipeline (simulated)" begin
        rng = MersenneTwister(789)
        n_samples = 12
        n_genes = 200

        # Design: intercept + one condition
        X = ones(n_samples, 2)
        X[7:12, 2] .= 1.0  # treatment in second half
        X[1:6, 2] .= 0.0

        # True dispersions following trend a1/μ + a0
        true_a0 = 0.05
        true_a1 = 1.0

        sf = ones(n_samples)
        K = zeros(Float64, n_samples, n_genes)

        for j in 1:n_genes
            basemean = 10.0^(1.0 + 2.0 * rand(rng))  # 10 to 1000
            α = true_a0 + true_a1 / basemean
            α *= exp(randn(rng) * 0.3)  # some noise
            for i in 1:n_samples
                μ = basemean * sf[i]
                K[i, j] = Float64(LongTails.rand_negbin(rng, μ, α))
            end
        end

        result = estimate_dispersions(K, X, sf)

        # Trend should recover approximately
        @test result.a0 > 0
        @test result.a1 > 0
        @test length(result.α_final) == n_genes
        @test all(isfinite, result.α_final)
        @test all(result.α_final .> 0)

        # MAP should be closer to trend than MLE for most genes
        n_closer = 0
        for j in 1:n_genes
            α_tr = LongTails.dispersion_trend(result.baseMeans[j], result.a0, result.a1)
            if abs(log(result.α_map[j]) - log(α_tr)) < abs(log(result.α_mle[j]) - log(α_tr))
                n_closer += 1
            end
        end
        @test n_closer / n_genes > 0.5  # MAP should be closer for majority
    end

    # =================================================================
    @testset "DSL macro" begin
        # Minimal
        m1 = @doseresponse begin
            dose = :MOI
            dose_transform = x -> log2(x + 1)
        end
        @test m1 isa DoseResponseModel
        @test m1.dose.column == :MOI
        @test m1.dose.transform(7999) ≈ log2(8000)
        @test isempty(m1.mechanisms)

        # With conditions
        m2 = @doseresponse begin
            @dag begin
                Dose → CHARM → Genes
                Dose → Toxicity → Genes
            end

            @conditions begin
                Sparse(:CHARM, :construct, [:PRNP173, :PRNP174])
                Dense(:Toxicity, :construct, [:PRNP173, :PRNP174, :PRNP183])
            end

            baseline ~ 1 + batch
            dose = :MOI
            dose_transform = x -> log2(x + 1)
        end

        @test length(m2.mechanisms) == 2
        @test m2.mechanisms[1].name == :CHARM
        @test m2.mechanisms[1].sparsity isa Sparse
        @test m2.mechanisms[2].name == :Toxicity
        @test m2.mechanisms[2].sparsity isa Dense
        @test m2.mechanisms[1].active_in[:construct] == [:PRNP173, :PRNP174]
        @test m2.mechanisms[2].active_in[:construct] == [:PRNP173, :PRNP174, :PRNP183]
        @test m2.baseline.terms == [:batch]
    end

    # =================================================================
    @testset "End-to-end: spike-and-slab recovers off-targets" begin
        rng = MersenneTwister(2024)

        # --- Design: 6 doses × 6 replicates = 36 samples ---
        doses_moi = [0, 500, 2000, 8000, 32000, 128000]
        n_reps = 6

        dose_vec = Float64[]
        for d in doses_moi, _ in 1:n_reps
            push!(dose_vec, Float64(d))
        end
        n_samples = length(dose_vec)
        log_doses = log2.(dose_vec .+ 1.0)

        # --- Simulate: 5 off-targets + 200 background ---
        n_ot = 5
        n_bg = 200
        n_genes = n_ot + n_bg

        # Off-target sigmoid params
        ot_ec50 = log2(8000 + 1)
        ot_hill = 1.0

        sf_true = exp.(randn(rng, n_samples) .* 0.1)
        sf_true ./= exp(sum(log, sf_true) / n_samples)

        K = zeros(Float64, n_samples, n_genes)
        gene_names = String[]

        for j in 1:n_genes
            basemean = 100.0 + rand(rng) * 400.0
            α = 0.05 + 0.5 / basemean

            if j <= n_ot
                push!(gene_names, "OT_$j")
            else
                push!(gene_names, "BG_$(j - n_ot)")
            end

            for i in 1:n_samples
                μ = basemean * sf_true[i]

                if j <= n_ot
                    emax = -(0.6 + rand(rng) * 0.4)  # 60-100% knockdown
                    frac = 1.0 / (1.0 + exp(-ot_hill * (log_doses[i] - ot_ec50)))
                    μ *= exp(emax * frac)
                end

                K[i, j] = Float64(LongTails.rand_negbin(rng, max(μ, 0.1), α))
            end
        end

        # --- Define model (minimal: just dose) ---
        model = @doseresponse begin
            @dag begin
                Dose → Response → Genes
            end

            @conditions begin
            end

            dose = :MOI
            dose_transform = x -> log2(x + 1)
        end

        design = (MOI = dose_vec,)

        # --- Fit ---
        result = LongTails.fit(model, K, design;
                               gene_names=gene_names, n_em=5, n_lbfgs=50,
                               min_count=5.0, max_components=1)

        @test result isa FitResult
        @test size(result.pips, 1) == n_genes

        pips = result.pips[:, 1]  # single component
        ot_pips = pips[1:n_ot]
        bg_pips = pips[n_ot+1:end]

        mean_ot = sum(ot_pips) / n_ot
        mean_bg = sum(bg_pips) / n_bg

        println("\n  OT mean PIP: $(round(mean_ot, digits=3))")
        println("  BG mean PIP: $(round(mean_bg, digits=3))")
        println("  π̂ = $(round(result.pi_estimates[1], digits=5))")
        ec50_moi = 2^result.hypers[1][1] - 1
        hill = exp(result.hypers[1][3])
        println("  EC50 ≈ $(round(ec50_moi, digits=0)), Hill ≈ $(round(hill, digits=2))")

        # Off-target PIPs should be higher than background
        @test mean_ot > mean_bg

        # At least some OT genes detected
        @test any(ot_pips .> 0.3)

        # Background mostly quiet (allow some noise with small gene sets)
        @test mean_bg < 0.3
    end

    # =================================================================
    @testset "Reference subtraction: CHARM + toxicity" begin
        rng = MersenneTwister(2024)

        # 3 constructs × 6 doses × 3 reps = 54 samples
        constructs = ["PRNP173", "PRNP173", "PRNP173",
                       "PRNP174", "PRNP174", "PRNP174",
                       "PRNP183", "PRNP183", "PRNP183"]
        doses_moi = [0, 500, 2000, 8000, 32000, 128000]

        construct_vec = String[]
        dose_vec = Float64[]
        for d in doses_moi
            for c in constructs
                push!(construct_vec, c)
                push!(dose_vec, Float64(d))
            end
        end
        n_samples = length(dose_vec)
        log_doses = log2.(dose_vec .+ 1.0)

        n_charm = 5
        n_tox = 50
        n_bg = 150
        n_genes = n_charm + n_tox + n_bg

        sf_true = exp.(randn(rng, n_samples) .* 0.1)
        sf_true ./= exp(sum(log, sf_true) / n_samples)

        K = zeros(Float64, n_samples, n_genes)
        gene_names = String[]

        for j in 1:n_genes
            basemean = 50.0 + rand(rng) * 450.0
            α = 0.05 + 0.5 / basemean

            if j <= n_charm
                push!(gene_names, "CHARM_$j")
            elseif j <= n_charm + n_tox
                push!(gene_names, "TOX_$(j - n_charm)")
            else
                push!(gene_names, "BG_$(j - n_charm - n_tox)")
            end

            for i in 1:n_samples
                μ = basemean * sf_true[i]
                ld = log_doses[i]
                c = construct_vec[i]

                # Toxicity: all constructs, high EC50
                if j <= n_charm + n_tox
                    tox_frac = 1.0 / (1.0 + exp(-2.5 * (ld - log2(32001))))
                    tox_emax = -0.5 + rand(rng) * 1.0 - 0.5  # bidirectional
                    μ *= exp(tox_emax * tox_frac)
                end

                # CHARM: only active constructs, low EC50
                if j <= n_charm && c in ("PRNP173", "PRNP174")
                    charm_frac = 1.0 / (1.0 + exp(-0.8 * (ld - log2(6001))))
                    charm_emax = -(0.5 + rand(rng) * 0.5)
                    μ *= exp(charm_emax * charm_frac)
                end

                K[i, j] = Float64(LongTails.rand_negbin(rng, max(μ, 0.1), α))
            end
        end

        # Model with reference subtraction
        model = @doseresponse begin
            @dag begin
                Dose → CHARM → Genes
                Dose → Toxicity → Genes
            end

            @conditions begin
                Sparse(:CHARM, :construct, [:PRNP173, :PRNP174])
                Dense(:Toxicity, :construct, [:PRNP173, :PRNP174, :PRNP183])
            end

            dose = :MOI
            dose_transform = x -> log2(x + 1)
        end

        design = (MOI = dose_vec, construct = construct_vec)

        result = LongTails.fit(model, K, design;
                               gene_names=gene_names, n_em=5, n_lbfgs=50,
                               min_count=5.0, max_components=1)

        @test result isa FitResult

        pips = result.pips[:, 1]
        charm_pips = pips[1:n_charm]
        tox_pips = pips[n_charm+1:n_charm+n_tox]
        bg_pips = pips[n_charm+n_tox+1:end]

        mean_charm = sum(charm_pips) / n_charm
        mean_tox = sum(tox_pips) / n_tox
        mean_bg = sum(bg_pips) / n_bg

        println("\n  CHARM mean PIP: $(round(mean_charm, digits=3))")
        println("  TOX mean PIP: $(round(mean_tox, digits=3))")
        println("  BG mean PIP: $(round(mean_bg, digits=3))")

        # CHARM should have higher PIPs than background
        @test mean_charm > mean_bg
        # Toxicity should be mostly subtracted out (low PIPs after reference removal)
        @test mean_tox < mean_charm
    end
end
