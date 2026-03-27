# =============================================================================
# fit(model, counts, design) — 3-class Laplace marginal likelihood
#
# Class 0 (null):     offset + slope * log_dose
# Class 1 (CHARM):    sigmoid, target-anchored, hierarchical EC50/Hill
# Class 2 (artifact): sigmoid, free EC50/Hill
#
# Per-gene class assignment via marginal likelihood (Laplace approx)
# + prior π weights → 3-way softmax → PIPs
# =============================================================================

using Base.Threads: @threads, nthreads, threadid
using Optim
using ADTypes: AutoForwardDiff
using ForwardDiff
using LinearAlgebra: det, I

# =============================================================================
# Result
# =============================================================================

struct FitResult
    pips::Matrix{Float64}                  # n_genes × 2 (CHARM, artifact)
    gene_params_charm::Matrix{Float64}     # n_genes × 4 [offset, raw_emax, z_ec50, z_hill]
    gene_params_artifact::Matrix{Float64}
    hypers_charm::Vector{Float64}          # [μ_ec50, σ_ec50, μ_hill, σ_hill]
    hypers_artifact::Vector{Float64}
    pi_charm::Float64
    pi_artifact::Float64
    dispersions::Vector{Float64}
    size_factors::Vector{Float64}
    gene_mask::BitVector
    gene_names::Vector{String}
    null_lls::Vector{Float64}
    charm_lls::Vector{Float64}             # marginal log-likelihoods (Laplace)
    artifact_lls::Vector{Float64}
    target_ec50::Float64
    target_hill::Float64
end

function Base.show(io::IO, r::FitResult)
    nf = length(r.null_lls)
    n_charm = count(>(0.5), r.pips[:, 1])
    n_art = count(>(0.5), r.pips[:, 2])
    hc = r.hypers_charm; ha = r.hypers_artifact
    @printf(io, "FitResult (%d genes)\n", nf)
    @printf(io, "  CHARM:    EC50≈%.0f Hill≈%.2f π=%.5f (%d PIP>0.5)\n",
            2^hc[1]-1, exp(hc[3]), r.pi_charm, n_charm)
    @printf(io, "  Artifact: EC50≈%.0f Hill≈%.2f π=%.5f (%d PIP>0.5)\n",
            2^ha[1]-1, exp(ha[3]), r.pi_artifact, n_art)
    @printf(io, "  Anchor:   EC50=%.0f, Hill=%.2f\n", 2^r.target_ec50-1, exp(r.target_hill))
end

# =============================================================================
# Helpers
# =============================================================================

function _compute_sf(K)
    n_s, n_g = size(K)
    lc = log.(K .+ 1.0)
    gm_per_gene = exp.(vec(sum(lc, dims=1) ./ n_s))
    r = (K .+ 1.0) ./ gm_per_gene'
    s = vec(mapslices(row -> (sr = sort(row); sr[(length(sr)+1)÷2]), r, dims=2))
    s ./= exp(sum(log, s) / n_s)
    s
end

function _get_column(data, name::Symbol)
    data isa NamedTuple ? getfield(data, name) :
    data isa AbstractDict ? data[name] :
    error("design must be NamedTuple or Dict")
end

# =============================================================================
# Per-gene negative log-posterior (ForwardDiff-compatible)
# =============================================================================

function _sigmoid_neglogpost(params, counts, log_ref, log_doses, sf, phi, hypers)
    offset, raw_emax, z_ec50, z_hill = params
    μe, σe, μh, σh = hypers

    log_emax = -log(one(offset) + exp(-raw_emax))  # -softplus → always ≤ 0
    logec50 = μe + σe * z_ec50
    hill = exp(μh + σh * z_hill)

    ll = zero(offset)
    for i in eachindex(counts)
        frac = one(offset) / (one(offset) + exp(-hill * (log_doses[i] - logec50)))
        log_mu = log_ref[i] + offset + frac * log_emax
        mu = max(exp(log_mu) * sf[i], 1e-10)
        r = phi
        p = r / (r + mu)
        ll += _loggamma(counts[i] + r) - _loggamma(counts[i] + one(counts[i])) -
              _loggamma(r) + r * log(p) + counts[i] * log1p(-p)
    end

    lp = -0.5 * offset^2 - 0.5 * ((log_emax + 1) / 1.5)^2 -
         0.5 * z_ec50^2 - 0.5 * z_hill^2

    return -(ll + lp)
end

"""
Laplace approximation of log marginal likelihood.
Returns (log_marginal, θ_map).
"""
function _laplace_marginal(counts, log_ref, log_doses, sf, phi, hypers, init)
    f = p -> _sigmoid_neglogpost(p, counts, log_ref, log_doses, sf, phi, hypers)

    res = optimize(f, init, LBFGS(),
                   Optim.Options(iterations=100, g_tol=1e-4);
                   autodiff=AutoForwardDiff())

    θ_map = Optim.minimizer(res)
    neglogpost_map = Optim.minimum(res)

    # Hessian at MAP
    H = ForwardDiff.hessian(f, θ_map)

    d = length(θ_map)
    H_reg = H + 1e-6 * I
    det_H = det(H_reg)

    if det_H <= 0 || !isfinite(det_H)
        return -neglogpost_map, θ_map
    end

    log_marginal = -neglogpost_map + 0.5 * d * log(2π) - 0.5 * log(det_H)
    return log_marginal, θ_map
end

# =============================================================================
# fit()
# =============================================================================

function fit(model::DoseResponseModel, counts::Matrix{<:Real}, design;
             gene_names::Union{Nothing, AbstractVector{<:AbstractString}}=nothing,
             dispersions::Union{Nothing, Vector{Float64}}=nothing,
             n_em::Int=3, min_count::Float64=10.0,
             pi_charm::Float64=15.0, pi_artifact::Float64=50.0)

    ng_total = size(counts, 2)
    K_all = Float64.(counts)
    dose_raw = _get_column(design, model.dose.column)

    # =========================================================================
    # Preprocessing
    # =========================================================================
    isnothing(model.reference) && error("Requires a reference construct")

    construct_col = nothing
    for (k, v) in (design isa NamedTuple ? pairs(design) : design)
        any(String(model.reference) .== string.(v)) && (construct_col = k; break)
    end
    isnothing(construct_col) && error("Reference $(model.reference) not found")

    col_vals = string.(_get_column(design, construct_col))
    ref_str = String(model.reference)
    ref_idx = findall(col_vals .== ref_str)
    act_idx = findall(col_vals .!= ref_str)

    K_ref = K_all[ref_idx, :]; K_act = K_all[act_idx, :]
    doses_act = Float64.(dose_raw[act_idx])
    doses_ref = Float64.(dose_raw[ref_idx])
    ld_act = model.dose.transform.(doses_act)
    ns_act = length(act_idx); ns_ref = length(ref_idx)

    sf_act = _compute_sf(K_act); sf_ref = _compute_sf(K_ref)
    println("Active: $ns_act samples, Reference ($ref_str): $ns_ref samples")

    # Dispersions
    sf_all = _compute_sf(K_all); ns_all = size(K_all, 1)
    baseMeans = Float64[sum(K_all[i, j] / sf_all[i] for i in 1:ns_all) / ns_all for j in 1:ng_total]
    α = isnothing(dispersions) ?
        Float64[4.0 / max(baseMeans[j], 1) + 0.1 for j in 1:ng_total] : dispersions
    phis = 1.0 ./ α

    # Filter
    ctrl = doses_act .== minimum(doses_act)
    ctrl_mean = Float64[sum(K_act[i, j] for i in findall(ctrl)) / sum(ctrl) for j in 1:ng_total]
    gene_mask = ctrl_mean .>= min_count
    !isnothing(dispersions) && (gene_mask .&= (dispersions .> 0))
    fi = findall(gene_mask); nf = length(fi)
    gnames = isnothing(gene_names) ? ["gene_$j" for j in 1:ng_total] : gene_names
    gnf = gnames[fi]
    println("Filtered: $nf / $ng_total genes")

    cf_act = K_act[:, fi]'; cf_ref = K_ref[:, fi]'
    phf = clamp.(phis[fi], 0.01, 1000.0)

    # Dose-matched reference means
    unique_mois = sort(unique(doses_ref))
    log_ref_means = zeros(nf, ns_act)
    for j in 1:nf
        dose_means = Dict{Float64, Float64}()
        for moi in unique_mois
            mk = doses_ref .== moi
            dose_means[moi] = max(sum(cf_ref[j, mk] ./ sf_ref[mk]) / sum(mk), 0.1)
        end
        for i in 1:ns_act
            log_ref_means[j, i] = log(dose_means[doses_act[i]])
        end
    end

    # =========================================================================
    # Fit target gene to get CHARM hypers
    # =========================================================================
    target_ec50 = _median(ld_act)
    target_loghill = 0.0
    target_σe = 1.0
    target_σh = 0.5

    if !isempty(model.targets)
        target_gene = String(first(model.targets)[2])
        tidx = findfirst(==(target_gene), gnf)
        if !isnothing(tidx)
            println("\n--- Fitting target gene: $target_gene ---")
            counts_t = collect(Float64, cf_act[tidx, :])
            log_ref_t = collect(Float64, log_ref_means[tidx, :])

            # Fit with wide uninformative prior to find MAP
            wide_hypers = Float64[_median(ld_act), 5.0, 0.0, 2.0]
            f_t = p -> _sigmoid_neglogpost(p, counts_t, log_ref_t, ld_act, sf_act,
                                            phf[tidx], wide_hypers)
            res_t = optimize(f_t, zeros(4), LBFGS(),
                            Optim.Options(iterations=200, g_tol=1e-6);
                            autodiff=AutoForwardDiff())
            θ_t = Optim.minimizer(res_t)

            # Extract fitted params as CHARM hypers
            log_emax_t = -log(1 + exp(-θ_t[2]))
            target_ec50 = wide_hypers[1] + wide_hypers[2] * θ_t[3]
            target_loghill = wide_hypers[3] + wide_hypers[4] * θ_t[4]

            @printf("  Fitted: EC50≈%.0f (log2=%.2f) Hill≈%.2f emax=%.2f\n",
                    2^target_ec50-1, target_ec50, exp(target_loghill), log_emax_t)

            # σ from target gene = uncertainty; use moderate defaults
            target_σe = 1.0   # allow ±1 log2 unit around target EC50
            target_σh = 0.5   # allow Hill variation
        end
    end

    # =========================================================================
    # Null LLs: offset + slope (Adam)
    # =========================================================================
    println("\nComputing null LLs (offset + slope)...")
    null_lls = zeros(nf)
    for j in 1:nf
        x = [0.0, 0.0]
        m = zeros(2); v = zeros(2); g = zeros(2)
        for t in 1:100
            g .= 0.0
            for i in 1:ns_act
                mu = max(exp(log_ref_means[j, i] + x[1] + x[2] * ld_act[i]) * sf_act[i], 0.01)
                r = phf[j] * (cf_act[j, i] - mu) / (phf[j] + mu)
                g[1] -= r; g[2] -= r * ld_act[i]
            end
            g[1] += x[1]; g[2] += x[2] / 0.25
            m .= 0.9 .* m .+ 0.1 .* g
            v .= 0.999 .* v .+ 0.001 .* g.^2
            mh = m ./ (1 - 0.9^t); vh = v ./ (1 - 0.999^t)
            x .-= 0.02 .* mh ./ (sqrt.(vh) .+ 1e-8)
        end
        ll = 0.0
        for i in 1:ns_act
            mu = max(exp(log_ref_means[j, i] + x[1] + x[2] * ld_act[i]) * sf_act[i], 0.01)
            ll += _nb_logpmf_causal(cf_act[j, i], mu, phf[j])
        end
        null_lls[j] = ll
    end

    # =========================================================================
    # Laplace marginal likelihoods — one pass, no EM
    # =========================================================================
    # CHARM: hypers from target gene fit
    hypers_charm = Float64[target_ec50, target_σe, target_loghill, target_σh]
    # Artifact: high EC50, steep Hill, wide σ
    hypers_artifact = Float64[log2(50001), 2.0, 0.7, 1.0]

    πc = pi_charm / nf
    πa = pi_artifact / nf

    params_charm = zeros(nf, 4)
    params_artifact = zeros(nf, 4)
    charm_lls = zeros(nf)
    artifact_lls = zeros(nf)
    pips = zeros(nf, 2)

    println("\n--- Laplace marginal likelihoods ($nf genes) ---")
    @printf("  CHARM:    EC50≈%.0f Hill≈%.2f σe=%.2f σh=%.2f\n",
            2^hypers_charm[1]-1, exp(hypers_charm[3]), hypers_charm[2], hypers_charm[4])
    @printf("  Artifact: EC50≈%.0f Hill≈%.2f σe=%.2f σh=%.2f\n",
            2^hypers_artifact[1]-1, exp(hypers_artifact[3]), hypers_artifact[2], hypers_artifact[4])

    Threads.@threads for j in 1:nf
        counts_j = collect(Float64, cf_act[j, :])
        log_ref_j = collect(Float64, log_ref_means[j, :])

        ml_c, θ_c = _laplace_marginal(counts_j, log_ref_j, ld_act, sf_act,
                                       phf[j], hypers_charm, zeros(4))
        charm_lls[j] = isfinite(ml_c) ? ml_c : null_lls[j]
        params_charm[j, :] .= θ_c

        ml_a, θ_a = _laplace_marginal(counts_j, log_ref_j, ld_act, sf_act,
                                       phf[j], hypers_artifact, zeros(4))
        artifact_lls[j] = isfinite(ml_a) ? ml_a : null_lls[j]
        params_artifact[j, :] .= θ_a

        # 3-way posterior
        lw_n = log(1 - πc - πa) + null_lls[j]
        lw_c = log(πc) + charm_lls[j]
        lw_a = log(πa) + artifact_lls[j]
        mx = max(lw_n, lw_c, lw_a)
        denom = exp(lw_n - mx) + exp(lw_c - mx) + exp(lw_a - mx)
        pips[j, 1] = exp(lw_c - mx) / denom
        pips[j, 2] = exp(lw_a - mx) / denom
    end

    # Report
    n_charm = count(>(0.5), pips[:, 1])
    n_art = count(>(0.5), pips[:, 2])
    @printf("  CHARM PIP>0.5: %d, Artifact PIP>0.5: %d\n", n_charm, n_art)

    FitResult(pips, params_charm, params_artifact,
              hypers_charm, hypers_artifact, πc, πa,
              phf, sf_act, gene_mask, gnf,
              null_lls, charm_lls, artifact_lls,
              target_ec50, target_loghill)
end
