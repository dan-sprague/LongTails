# =============================================================================
# Constrained interaction model for CHARM detection
#
# Joint NB GLM on two constructs (active + reference):
#   Reference: log(μ) = log(sf) + X_shared * β   (shared dose effects, IRLS)
#   Active:    log(μ) = log(sf) + X_shared * β + emax * sigmoid(logdose - logec50)
#
# The sigmoid adds 2 params (emax, logec50) constrained to the active construct.
# Hill fixed = 1. Shared dose effects (7 linear params) profiled out by IRLS.
#
# Inference: Laplace marginal likelihood on (emax, logec50) with hierarchical
# prior on logec50 ~ N(μ_ec50, σ_ec50). EM learns μ_ec50, σ_ec50, and π.
# =============================================================================

# =============================================================================
# Per-gene profile likelihood
#
# For fixed (emax, logec50), augment the design matrix with a sigmoid column
# for active-construct samples, then fit via IRLS to get profiled log-likelihood.
# =============================================================================

"""
    _sigmoid_column!(col, log_doses, is_active, emax, logec50)

Fill `col` with the sigmoid contribution: emax * sigmoid(logdose - logec50)
for active samples, 0 for reference samples. This becomes an offset in IRLS.
"""
function _sigmoid_offset!(offset, log_doses, is_active, emax, logec50)
    @inbounds for i in eachindex(offset)
        if is_active[i]
            frac = 1.0 / (1.0 + exp(-(log_doses[i] - logec50)))
            offset[i] = emax * frac
        else
            offset[i] = 0.0
        end
    end
end

"""
    _fit_interaction_mu!(μ_hat, counts, X, sf, α, sigmoid_offset; maxiter=25)

IRLS for the shared linear params with sigmoid as a fixed offset.
Model: log(μ_hat_i) = X_i · β + sigmoid_offset_i
       E[y_i] = sf_i * μ_hat_i
"""
function _fit_interaction_mu!(μ_hat::Vector{Float64}, counts::Vector{Float64},
                               X::Matrix{Float64}, sf::Vector{Float64},
                               α::Float64, sigmoid_offset::Vector{Float64};
                               maxiter::Int=25)
    n = length(counts)
    p = size(X, 2)
    minmu = 0.5

    β = zeros(p)
    s = 0.0
    for i in 1:n
        s += max(counts[i] / sf[i], minmu)
    end
    β[1] = log(s / n)

    @inbounds for i in 1:n
        xb = sigmoid_offset[i]
        for j in 1:p
            xb += X[i, j] * β[j]
        end
        μ_hat[i] = max(exp(xb), minmu)
    end

    for iter in 1:maxiter
        # WLS
        XtWX = zeros(p, p)
        XtWz = zeros(p)
        @inbounds for i in 1:n
            mu_sf = μ_hat[i] * sf[i]
            w = mu_sf / (1.0 + α * mu_sf)
            z = log(μ_hat[i]) + (counts[i] - mu_sf) / mu_sf - sigmoid_offset[i]
            for a in 1:p
                XtWz[a] += w * X[i, a] * z
                for b in a:p
                    XtWX[a, b] += w * X[i, a] * X[i, b]
                end
            end
        end
        @inbounds for a in 1:p
            XtWX[a, a] += 1e-8
            for b in a+1:p
                XtWX[b, a] = XtWX[a, b]
            end
        end

        β_new = XtWX \ XtWz
        any(!isfinite, β_new) && break

        maxdiff = 0.0
        @inbounds for i in 1:n
            xb = sigmoid_offset[i]
            for j in 1:p
                xb += X[i, j] * β_new[j]
            end
            μ_hat[i] = max(exp(xb), minmu)
        end
        for j in 1:p
            maxdiff = max(maxdiff, abs(β_new[j] - β[j]))
        end
        β .= β_new
        maxdiff < 1e-8 && break
    end
end

"""
    _nb_loglik(counts, μ_hat, sf, α)

NB log-likelihood (DESeq2 parameterization: Var = μ + α·μ²).
"""
function _nb_loglik_interaction(counts::Vector{Float64}, μ_hat::Vector{Float64},
                                 sf::Vector{Float64}, α::Float64)
    ll = 0.0
    ϕ = 1.0 / α  # size parameter
    @inbounds for i in eachindex(counts)
        mu = max(μ_hat[i] * sf[i], 1e-10)
        p = ϕ / (ϕ + mu)
        ll += _loggamma(counts[i] + ϕ) - _loggamma(counts[i] + 1.0) -
              _loggamma(ϕ) + ϕ * log(p) + counts[i] * log1p(-p)
    end
    ll
end

"""
    _profile_loglik(emax, logec50, counts, X, sf, α, log_doses, is_active, μ_hat, sig_off)

Profile log-likelihood: fix sigmoid params, fit linear params via IRLS, return LL.
Mutates μ_hat and sig_off in place.
"""
function _profile_loglik(emax::Float64, logec50::Float64,
                          counts::Vector{Float64}, X::Matrix{Float64},
                          sf::Vector{Float64}, α::Float64,
                          log_doses::Vector{Float64}, is_active::BitVector,
                          μ_hat::Vector{Float64}, sig_off::Vector{Float64})
    _sigmoid_offset!(sig_off, log_doses, is_active, emax, logec50)
    _fit_interaction_mu!(μ_hat, counts, X, sf, α, sig_off)
    _nb_loglik_interaction(counts, μ_hat, sf, α)
end

# =============================================================================
# L-BFGS on the 2D sigmoid params, with profiled linear params
# =============================================================================

"""
    _fit_sigmoid_params(counts, X, sf, α, log_doses, is_active, hypers;
                         n_lbfgs=50)

Fit (emax, logec50) by maximizing profile log-likelihood + prior.
Returns (emax, logec50, profile_ll_at_map).
"""
function _fit_sigmoid_params(counts::Vector{Float64}, X::Matrix{Float64},
                              sf::Vector{Float64}, α::Float64,
                              log_doses::Vector{Float64}, is_active::BitVector,
                              hypers::Vector{Float64};
                              n_lbfgs::Int=50)
    μ_ec50, σ_ec50, σ_emax = hypers
    n = length(counts)
    μ_hat = Vector{Float64}(undef, n)
    sig_off = Vector{Float64}(undef, n)

    # x = [emax, logec50]
    x = Float64[-0.5, μ_ec50]
    ws = LBFGSWorkspace(2, 5)

    function fg!(g_out, x_in)
        emax, logec50 = x_in

        ll = _profile_loglik(emax, logec50, counts, X, sf, α, log_doses, is_active,
                              μ_hat, sig_off)

        # Half-normal prior on emax (emax < 0 for knockdown)
        # log p(emax) = -0.5*(emax/σ)² for emax < 0, -Inf for emax > 0
        lp_emax = emax > 0 ? -100.0 * emax : -0.5 * (emax / σ_emax)^2
        lp = lp_emax - 0.5 * ((logec50 - μ_ec50) / σ_ec50)^2

        obj = -(ll + lp)

        # Numerical gradient (2 params, cheap since IRLS is fast)
        h = 1e-5
        for k in 1:2
            x_plus = copy(x_in); x_plus[k] += h
            ll_plus = _profile_loglik(x_plus[1], x_plus[2], counts, X, sf, α,
                                       log_doses, is_active, μ_hat, sig_off)
            lp_emax_plus = x_plus[1] > 0 ? -100.0 * x_plus[1] : -0.5 * (x_plus[1] / σ_emax)^2
            lp_plus = lp_emax_plus - 0.5 * ((x_plus[2] - μ_ec50) / σ_ec50)^2
            g_out[k] = (-(ll_plus + lp_plus) - obj) / h
        end

        return obj
    end

    f_min, _ = lbfgs!(fg!, x, ws; maxiter=n_lbfgs, gtol=1e-4)

    # Final profile LL (without prior, for marginal likelihood)
    ll_map = _profile_loglik(x[1], x[2], counts, X, sf, α, log_doses, is_active,
                              μ_hat, sig_off)

    return x[1], x[2], ll_map
end

# =============================================================================
# Laplace marginal likelihood on the 2 sigmoid params
# =============================================================================

function _laplace_marginal_2d(emax, logec50, ll_map, counts, X, sf, α,
                               log_doses, is_active, hypers)
    μ_ec50, σ_ec50, σ_emax = hypers
    n = length(counts)
    μ_hat = Vector{Float64}(undef, n)
    sig_off = Vector{Float64}(undef, n)

    # Compute Hessian of neg-log-posterior at MAP via finite differences
    h = 1e-4
    x0 = Float64[emax, logec50]

    function neg_log_post(x)
        ll = _profile_loglik(x[1], x[2], counts, X, sf, α, log_doses, is_active,
                              μ_hat, sig_off)
        lp_emax = x[1] > 0 ? -100.0 * x[1] : -0.5 * (x[1] / σ_emax)^2
        lp = lp_emax - 0.5 * ((x[2] - μ_ec50) / σ_ec50)^2
        -(ll + lp)
    end

    f0 = neg_log_post(x0)
    H = zeros(2, 2)
    for i in 1:2, j in i:2
        ei = zeros(2); ej = zeros(2)
        ei[i] = h; ej[j] = h
        fpp = neg_log_post(x0 .+ ei .+ ej)
        fpm = neg_log_post(x0 .+ ei .- ej)
        fmp = neg_log_post(x0 .- ei .+ ej)
        fmm = neg_log_post(x0 .- ei .- ej)
        H[i, j] = (fpp - fpm - fmp + fmm) / (4 * h^2)
        H[j, i] = H[i, j]
    end

    # Regularize
    H[1, 1] += 1e-6
    H[2, 2] += 1e-6

    det_H = H[1, 1] * H[2, 2] - H[1, 2] * H[2, 1]
    if det_H <= 0 || !isfinite(det_H)
        lp_emax = emax > 0 ? -100.0 * emax : -0.5 * (emax / σ_emax)^2
        lp = lp_emax - 0.5 * ((logec50 - μ_ec50) / σ_ec50)^2
        return ll_map + lp
    end

    # Laplace: log P(D|CHARM) ≈ log P(D,θ*|CHARM) + log(2π) - 0.5*log|H|
    lp_emax = emax > 0 ? -100.0 * emax : -0.5 * (emax / σ_emax)^2
    lp_map = lp_emax - 0.5 * ((logec50 - μ_ec50) / σ_ec50)^2
    log_marginal = ll_map + lp_map + log(2π) - 0.5 * log(det_H)

    return log_marginal
end

# =============================================================================
# Main entry point: fit_interaction
# =============================================================================

struct InteractionResult
    pips::Vector{Float64}
    emaxs::Vector{Float64}
    logec50s::Vector{Float64}
    null_lls::Vector{Float64}
    charm_lls::Vector{Float64}
    gene_names::Vector{String}
    gene_mask::BitVector
    hypers::Vector{Float64}       # [μ_ec50, σ_ec50, σ_emax]
    pi_charm::Float64
end

function Base.show(io::IO, r::InteractionResult)
    nf = length(r.pips)
    n_pip05 = count(>(0.5), r.pips)
    @printf(io, "InteractionResult (%d genes)\n", nf)
    @printf(io, "  EC50: μ=%.2f (≈%.0f MOI), σ=%.2f\n",
            r.hypers[1], 2^r.hypers[1]-1, r.hypers[2])
    @printf(io, "  π=%.5f, PIP>0.5: %d\n", r.pi_charm, n_pip05)
end

"""
    fit_interaction(K_act, K_ref, doses_act, doses_ref;
                    gene_names, dispersions, n_em, min_count,
                    anchor_gene, pi_init)

Fit the constrained interaction model.

- `K_act`: n_samples_act × n_genes count matrix (active construct)
- `K_ref`: n_samples_ref × n_genes count matrix (reference construct)
- `doses_act`, `doses_ref`: MOI per sample
- `anchor_gene`: name of the target gene (e.g., "PRNP") to initialize EC50
"""
function fit_interaction(K_act::Matrix{<:Real}, K_ref::Matrix{<:Real},
                          doses_act::Vector{Float64}, doses_ref::Vector{Float64};
                          gene_names::AbstractVector{<:AbstractString}=String[],
                          dispersions::Union{Nothing, Vector{Float64}}=nothing,
                          n_em::Int=5, min_count::Float64=10.0,
                          anchor_gene::String="PRNP",
                          pi_init::Float64=0.01)

    ns_act = size(K_act, 1); ns_ref = size(K_ref, 1)
    n_genes = size(K_act, 2)
    ns_total = ns_act + ns_ref

    K_act_f = Float64.(K_act); K_ref_f = Float64.(K_ref)

    # Size factors
    sf_act = estimate_size_factors(K_act_f)
    sf_ref = estimate_size_factors(K_ref_f)
    sf_all = vcat(sf_act, sf_ref)

    # Log doses
    ld_act = log2.(doses_act .+ 1.0)
    ld_ref = log2.(doses_ref .+ 1.0)
    ld_all = vcat(ld_act, ld_ref)

    # Active indicator
    is_active = BitVector(vcat(trues(ns_act), falses(ns_ref)))

    # Shared design matrix: intercept + construct + dose dummies
    unique_doses = sort(unique(vcat(ld_act, ld_ref)))
    n_dose_levels = length(unique_doses)
    dose_map = Dict(d => k for (k, d) in enumerate(unique_doses))

    p_shared = 1 + 1 + (n_dose_levels - 1)  # intercept + construct + dose dummies
    X_shared = zeros(ns_total, p_shared)
    for i in 1:ns_total
        X_shared[i, 1] = 1.0                              # intercept
        X_shared[i, 2] = is_active[i] ? 1.0 : 0.0         # construct
        dk = dose_map[ld_all[i]]
        if dk > 1
            X_shared[i, 2 + dk - 1] = 1.0                 # dose dummy
        end
    end

    # Null design: intercept + construct + dose dummies + construct×dose interaction
    p_null = p_shared + (n_dose_levels - 1)
    X_null = zeros(ns_total, p_null)
    X_null[:, 1:p_shared] .= X_shared
    for i in 1:ns_total
        dk = dose_map[ld_all[i]]
        if dk > 1 && is_active[i]
            X_null[i, p_shared + dk - 1] = 1.0
        end
    end

    println("Design: $ns_total samples, shared=$p_shared params, null=$p_null params")

    # Filter genes
    ctrl_idx = findall(doses_act .== minimum(doses_act))
    ctrl_mean = Float64[sum(K_act_f[i, j] for i in ctrl_idx) / length(ctrl_idx) for j in 1:n_genes]
    gene_mask = ctrl_mean .>= min_count
    fi = findall(gene_mask)
    nf = length(fi)
    gnames = isempty(gene_names) ? ["gene_$j" for j in 1:n_genes] : gene_names
    gnf = gnames[fi]
    println("Filtered: $nf / $n_genes genes")

    # Dispersions
    K_all = vcat(K_act_f, K_ref_f)
    if isnothing(dispersions)
        println("Estimating dispersions...")
        disp_result = estimate_dispersions(K_all, X_shared, sf_all)
        α_all = disp_result.α_final
    else
        α_all = dispersions
    end
    αf = α_all[fi]

    # Stack counts
    counts_stacked = [vcat(K_act_f[:, fi[idx]], K_ref_f[:, fi[idx]]) for idx in 1:nf]

    # =========================================================================
    # Null log-likelihoods (free interaction via IRLS)
    # =========================================================================
    println("Computing null LLs (additive: construct + dose, no interaction)...")
    null_lls = zeros(nf)

    let scratch = [DispScratch(ns_total, size(X_shared, 2)) for _ in 1:Base.Threads.maxthreadid()]
        @threads :static for idx in 1:nf
            s = scratch[threadid()]
            _fit_mu!(counts_stacked[idx], X_shared, sf_all, αf[idx], s)
            null_lls[idx] = _nb_loglik_interaction(counts_stacked[idx], s.mu_hat, sf_all, αf[idx])
        end
    end

    # =========================================================================
    # Fit anchor gene → initialize EC50
    # =========================================================================
    anchor_idx = findfirst(==(anchor_gene), gnf)
    median_ld = _median(ld_act)

    if !isnothing(anchor_idx)
        println("Fitting anchor gene: $anchor_gene")
        init_hypers = Float64[median_ld, 3.0, 2.0]  # wide prior
        emax_a, ec50_a, _ = _fit_sigmoid_params(
            counts_stacked[anchor_idx], X_shared, sf_all, αf[anchor_idx],
            ld_all, is_active, init_hypers; n_lbfgs=100)
        @printf("  Anchor: emax=%.3f, EC50≈%.0f (log2=%.2f)\n",
                emax_a, 2^ec50_a - 1, ec50_a)
    else
        println("Warning: anchor gene $anchor_gene not found, using median dose")
        ec50_a = median_ld
    end

    # =========================================================================
    # EM: fit all genes, learn hierarchical EC50 prior and π
    # =========================================================================
    hypers = Float64[ec50_a, 1.5, 1.5]  # [μ_ec50, σ_ec50, σ_emax]
    π_charm = pi_init

    emaxs = zeros(nf)
    logec50s = fill(hypers[1], nf)
    charm_lls = zeros(nf)
    pips = zeros(nf)

    for em in 1:n_em
        # E-step: fit sigmoid params, compute Laplace marginal, compute PIPs
        @threads for idx in 1:nf
            emax, logec50, ll_map = _fit_sigmoid_params(
                counts_stacked[idx], X_shared, sf_all, αf[idx],
                ld_all, is_active, hypers; n_lbfgs=30)
            emaxs[idx] = emax
            logec50s[idx] = logec50

            charm_lls[idx] = _laplace_marginal_2d(
                emax, logec50, ll_map, counts_stacked[idx], X_shared, sf_all,
                αf[idx], ld_all, is_active, hypers)
        end

        # PIPs
        for idx in 1:nf
            lw_null = log(1 - π_charm) + null_lls[idx]
            lw_charm = log(π_charm) + charm_lls[idx]
            mx = max(lw_null, lw_charm)
            pips[idx] = exp(lw_charm - mx) / (exp(lw_null - mx) + exp(lw_charm - mx))
        end

        # M-step: update σ_ec50 and π (μ_ec50 stays anchored)
        total_pip = sum(pips)
        π_charm = clamp(total_pip / nf, 1e-6, 1.0 - 1e-6)

        σ_ec50_new = sqrt(sum(pips[i] * (logec50s[i] - hypers[1])^2 for i in 1:nf) /
                          max(total_pip, 1e-10))
        hypers[2] = clamp(σ_ec50_new, 0.5, 5.0)

        σ_emax_new = sqrt(sum(pips[i] * emaxs[i]^2 for i in 1:nf) / max(total_pip, 1e-10))
        hypers[3] = clamp(σ_emax_new, 0.3, 5.0)

        n_pip05 = count(>(0.5), pips)
        @printf("  EM %d: π=%.5f σ_ec50=%.2f σ_emax=%.2f PIP>0.5=%d\n",
                em, π_charm, hypers[2], hypers[3], n_pip05)
    end

    InteractionResult(pips, emaxs, logec50s, null_lls, charm_lls,
                      gnf, gene_mask, hypers, π_charm)
end
