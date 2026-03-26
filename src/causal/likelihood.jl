# =============================================================================
# NegBin sigmoid likelihood with arbitrary design matrix and K components.
# Analytical gradients verified against ForwardDiff.
# Uses LongTails._loggamma (no SpecialFunctions dependency).
# =============================================================================

@inline _sigmoid(x) = one(x) / (one(x) + exp(-x))
@inline _softplus(x) = x > 30 ? x : log(one(x) + exp(x))

# NB logpmf using our _loggamma (type-generic for ForwardDiff)
@inline function _nb_logpmf_causal(k, mu, phi)
    mu = max(mu, 1e-10)
    r = phi
    p = phi / (phi + mu)
    _loggamma(k + r) - _loggamma(k + one(k)) - _loggamma(r) + r * log(p) + k * log1p(-p)
end

# =============================================================================
# Parameter layout: [β_1..β_P, emax_1, z_ec50_1, z_hill_1, ..., emax_K, z_ec50_K, z_hill_K]
# =============================================================================

const PARAMS_PER_COMPONENT = 3

param_length(n_covariates::Int, n_components::Int) = n_covariates + PARAMS_PER_COMPONENT * n_components
component_offset(n_covariates::Int, k::Int) = n_covariates + (k - 1) * PARAMS_PER_COMPONENT

# =============================================================================
# Type-generic negative log-posterior (ForwardDiff compatible)
# =============================================================================

function gene_neglogpost(params, counts, X, log_doses, sf, phi,
                         hypers_all, active_masks)
    n_samples = length(counts)
    P = size(X, 2)
    K = length(active_masks)

    ll = zero(eltype(params))

    @inbounds for i in 1:n_samples
        log_mu = zero(eltype(params))
        for p in 1:P
            log_mu += X[i, p] * params[p]
        end

        for k in 1:K
            active_masks[k][i] || continue
            off = component_offset(P, k)
            emax   = params[off + 1]
            z_ec50 = params[off + 2]
            z_hill = params[off + 3]

            logec50 = hypers_all[k, 1] + hypers_all[k, 2] * z_ec50
            hill    = exp(hypers_all[k, 3] + hypers_all[k, 4] * z_hill)
            frac    = _sigmoid(hill * (log_doses[i] - logec50))
            log_mu += emax * frac
        end

        mu = max(exp(log_mu) * sf[i], 1e-10)
        ll += _nb_logpmf_causal(counts[i], mu, phi)
    end

    lp = zero(eltype(params))
    if P >= 1
        lp += -0.5 * ((params[1] - 5.0) / 3.0)^2
        for p in 2:P
            lp += -0.5 * (params[p] / 10.0)^2
        end
    end
    for k in 1:K
        off = component_offset(P, k)
        lp += -0.5 * (params[off + 1] / 1.5)^2
        lp += -0.5 * params[off + 2]^2
        lp += -0.5 * params[off + 3]^2
    end

    return -(ll + lp)
end

# =============================================================================
# Analytical gradient (Float64 only, verified against ForwardDiff)
# =============================================================================

function gene_neglogpost_fg!(F, G, params::Vector{Float64},
                             counts::Vector{Float64},
                             X::Matrix{Float64},
                             log_doses::Vector{Float64},
                             sf::Vector{Float64},
                             phi::Float64,
                             hypers_all::Matrix{Float64},
                             active_masks::Vector{BitVector})
    n_samples = length(counts)
    P = size(X, 2)
    K = length(active_masks)

    ll = 0.0
    if G !== nothing
        G .= 0.0
    end

    @inbounds for i in 1:n_samples
        log_mu = 0.0
        for p in 1:P
            log_mu += X[i, p] * params[p]
        end

        for k in 1:K
            active_masks[k][i] || continue
            off = component_offset(P, k)
            emax   = params[off + 1]
            z_ec50 = params[off + 2]
            z_hill = params[off + 3]

            mu_ec50   = hypers_all[k, 1]
            sig_ec50  = hypers_all[k, 2]
            mu_log_h  = hypers_all[k, 3]
            sig_log_h = hypers_all[k, 4]

            logec50 = mu_ec50 + sig_ec50 * z_ec50
            hill    = exp(mu_log_h + sig_log_h * z_hill)
            frac    = _sigmoid(hill * (log_doses[i] - logec50))
            log_mu += emax * frac
        end

        mu = max(exp(log_mu) * sf[i], 1e-10)
        ll += _nb_logpmf_causal(counts[i], mu, phi)

        if G !== nothing
            r = phi * (counts[i] - mu) / (phi + mu)

            for p in 1:P
                G[p] -= r * X[i, p]
            end

            for k in 1:K
                active_masks[k][i] || continue
                off = component_offset(P, k)
                emax   = params[off + 1]
                z_ec50 = params[off + 2]
                z_hill = params[off + 3]

                mu_ec50   = hypers_all[k, 1]
                sig_ec50  = hypers_all[k, 2]
                mu_log_h  = hypers_all[k, 3]
                sig_log_h = hypers_all[k, 4]

                logec50 = mu_ec50 + sig_ec50 * z_ec50
                hill    = exp(mu_log_h + sig_log_h * z_hill)
                frac    = _sigmoid(hill * (log_doses[i] - logec50))
                dfrac   = frac * (1.0 - frac)

                G[off + 1] -= r * frac
                G[off + 2] -= r * emax * dfrac * (-hill) * sig_ec50
                G[off + 3] -= r * emax * dfrac * (log_doses[i] - logec50) * hill * sig_log_h
            end
        end
    end

    if G !== nothing
        if P >= 1
            G[1] += (params[1] - 5.0) / 9.0
            for p in 2:P
                G[p] += params[p] / 100.0
            end
        end
        for k in 1:K
            off = component_offset(P, k)
            G[off + 1] += params[off + 1] / 2.25
            G[off + 2] += params[off + 2]
            G[off + 3] += params[off + 3]
        end
    end

    F !== nothing && return -(ll + _prior_loglik(params, P, K))
    return nothing
end

function _prior_loglik(params, P::Int, K::Int)
    lp = 0.0
    if P >= 1
        lp += -0.5 * ((params[1] - 5.0) / 3.0)^2
        for p in 2:P
            lp += -0.5 * (params[p] / 10.0)^2
        end
    end
    for k in 1:K
        off = component_offset(P, k)
        lp += -0.5 * (params[off + 1] / 1.5)^2
        lp += -0.5 * params[off + 2]^2
        lp += -0.5 * params[off + 3]^2
    end
    return lp
end

# =============================================================================
# Null model & sigmoid data log-likelihood
# =============================================================================

function null_loglik(counts::AbstractVector{Float64}, sf::AbstractVector{Float64}, phi::Float64)
    total_k = sum(counts)
    total_sf = sum(sf)
    mu_null = max(total_k / total_sf, 0.1)
    ll = 0.0
    @inbounds for i in eachindex(counts)
        ll += _nb_logpmf_causal(counts[i], mu_null * sf[i], phi)
    end
    return ll
end

function sigmoid_data_loglik(params::Vector{Float64}, counts::Vector{Float64},
                             X::Matrix{Float64}, log_doses::Vector{Float64},
                             sf::Vector{Float64}, phi::Float64,
                             hypers_all::Matrix{Float64}, active_masks::Vector{BitVector})
    P = size(X, 2)
    K = length(active_masks)
    ll = 0.0
    @inbounds for i in eachindex(counts)
        log_mu = 0.0
        for p in 1:P
            log_mu += X[i, p] * params[p]
        end
        for k in 1:K
            active_masks[k][i] || continue
            off = component_offset(P, k)
            logec50 = hypers_all[k, 1] + hypers_all[k, 2] * params[off + 2]
            hill    = exp(hypers_all[k, 3] + hypers_all[k, 4] * params[off + 3])
            frac    = _sigmoid(hill * (log_doses[i] - logec50))
            log_mu += params[off + 1] * frac
        end
        mu = max(exp(log_mu) * sf[i], 1e-10)
        ll += _nb_logpmf_causal(counts[i], mu, phi)
    end
    return ll
end
