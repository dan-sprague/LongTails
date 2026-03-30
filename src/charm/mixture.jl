# =============================================================================
# Three-class Laplace EM mixture model: null / CHARM / toxicity
# =============================================================================

_mean(x) = sum(x) / length(x)

"""
    _nb_logpmf_theta(k, mu, theta)

NB log-PMF using theta (= 1/alpha) parameterization.
"""
@inline function _nb_logpmf_theta(k, mu, theta)
    mu = max(mu, 1e-10)
    _loggamma(k + theta) - _loggamma(k + 1.0) - _loggamma(theta) +
    theta * log(theta / (theta + mu)) + k * log(mu / (theta + mu))
end

"""
    _null_loglik(counts, sf, theta)

Null model log-likelihood: flat expression (single intercept).
"""
function _null_loglik(counts::Vector{Float64}, sf::Vector{Float64}, theta::Float64)
    mu_hat = max(sum(counts) / sum(sf), 0.1)
    ll = 0.0
    @inbounds for i in eachindex(counts)
        ll += _nb_logpmf_theta(counts[i], mu_hat * sf[i], theta)
    end
    ll
end

"""
    _neglogpost(lb, beta, counts, sf, theta, shape, sigma2_beta)

Negative log-posterior for one gene under an alternative class.
log(mu_i) = lb + beta * shape[i], with priors on lb and beta.
"""
function _neglogpost(lb::Float64, beta::Float64,
                     counts::Vector{Float64}, sf::Vector{Float64},
                     theta::Float64, shape::Vector{Float64},
                     sigma2_beta::Float64)
    nll = 0.0
    @inbounds for i in eachindex(counts)
        mu = max(exp(lb + beta * shape[i]) * sf[i], 1e-10)
        nll -= _nb_logpmf_theta(counts[i], mu, theta)
    end
    nll += 0.5 * beta^2 / sigma2_beta
    nll += 0.5 * (lb - 5.0)^2 / 9.0
    nll
end

"""
    _marginal_loglik(counts, sf, theta, shape, sigma2_beta)

Laplace approximation of marginal log-likelihood under an alternative class.
MAP via grid search, Hessian via finite differences.
"""
function _marginal_loglik(counts::Vector{Float64}, sf::Vector{Float64},
                          theta::Float64, shape::Vector{Float64},
                          sigma2_beta::Float64)
    mu_hat = max(sum(counts) / sum(sf), 0.1)
    lb0 = log(mu_hat)

    best_nll = Inf
    best_lb = lb0
    best_beta = 0.0

    # Coarse grid
    @inbounds for bi in -40:1:10
        beta = bi * 0.1
        for li in -10:1:10
            lb = lb0 + li * 0.1
            nll = _neglogpost(lb, beta, counts, sf, theta, shape, sigma2_beta)
            if nll < best_nll
                best_nll = nll
                best_lb = lb
                best_beta = beta
            end
        end
    end

    # Fine grid
    @inbounds for bi in -15:1:15
        beta = best_beta + bi * 0.01
        for li in -10:1:10
            lb = best_lb + li * 0.02
            nll = _neglogpost(lb, beta, counts, sf, theta, shape, sigma2_beta)
            if nll < best_nll
                best_nll = nll
                best_lb = lb
                best_beta = beta
            end
        end
    end

    # Hessian at MAP (finite differences)
    eps = 1e-4
    f0 = best_nll

    h11 = (_neglogpost(best_lb + eps, best_beta, counts, sf, theta, shape, sigma2_beta) -
           2*f0 +
           _neglogpost(best_lb - eps, best_beta, counts, sf, theta, shape, sigma2_beta)) / eps^2

    h22 = (_neglogpost(best_lb, best_beta + eps, counts, sf, theta, shape, sigma2_beta) -
           2*f0 +
           _neglogpost(best_lb, best_beta - eps, counts, sf, theta, shape, sigma2_beta)) / eps^2

    h12 = (_neglogpost(best_lb + eps, best_beta + eps, counts, sf, theta, shape, sigma2_beta) -
           _neglogpost(best_lb + eps, best_beta - eps, counts, sf, theta, shape, sigma2_beta) -
           _neglogpost(best_lb - eps, best_beta + eps, counts, sf, theta, shape, sigma2_beta) +
           _neglogpost(best_lb - eps, best_beta - eps, counts, sf, theta, shape, sigma2_beta)) / (4*eps^2)

    h11 = max(h11, 1e-4)
    h22 = max(h22, 1e-4)
    det_H = max(h11 * h22 - h12^2, 1e-8)

    log_marginal = -best_nll + log(2π) - 0.5 * log(det_H)

    return log_marginal, best_beta
end

"""
    em_mixture(data, charm_shape, tox_shape; n_em=5, progress=nothing)

Run 3-class Laplace EM mixture model.

Arguments:
- data: CharmData with active construct counts and dispersions
- charm_shape: Vector{Float64} of CHARM sigmoid evaluated at each sample's dose
- tox_shape: Vector{Float64} of toxicity shape evaluated at each sample's dose
- n_em: number of EM iterations
- progress: optional callback (em_iter, pi_null, pi_charm, pi_tox, elapsed) for UI

Returns EMResult.
"""
function em_mixture(data::CharmData,
                    charm_shape_doses::Vector{Float64},
                    tox_shape_doses::Vector{Float64};
                    n_em::Int=5,
                    progress=nothing)
    nf = length(data.fi)
    ns_act = size(data.K_act, 1)

    # Expand dose-level shapes to per-sample vectors
    charm_shape = Float64[charm_shape_doses[findfirst(==(data.doses_act[i]), data.unique_doses)]
                          for i in 1:ns_act]
    tox_shape = Float64[tox_shape_doses[findfirst(==(data.doses_act[i]), data.unique_doses)]
                        for i in 1:ns_act]

    sf_act = data.sf_act

    pi_null = 0.95
    pi_charm = 0.025
    pi_tox = 0.025
    sigma2_charm = 1.0
    sigma2_tox = 1.0

    pip_null = ones(nf)
    pip_charm = zeros(nf)
    pip_tox = zeros(nf)
    beta_charm = zeros(nf)
    beta_tox = zeros(nf)
    ll_null = zeros(nf)
    ll_charm = zeros(nf)
    ll_tox = zeros(nf)

    for em in 1:n_em
        t0 = time()

        @threads for idx in 1:nf
            gi = data.fi[idx]
            counts = Float64[data.K_act[i, gi] for i in 1:ns_act]
            maximum(counts) < 5 && continue

            alpha = data.dispersions[idx]
            theta = 1.0 / alpha

            # Null (first iteration only)
            if em == 1
                ll_null[idx] = _null_loglik(counts, sf_act, theta)
            end

            # CHARM
            ll_c, b_c = _marginal_loglik(counts, sf_act, theta, charm_shape, sigma2_charm)
            ll_charm[idx] = ll_c
            beta_charm[idx] = b_c

            # Tox
            ll_t, b_t = _marginal_loglik(counts, sf_act, theta, tox_shape, sigma2_tox)
            ll_tox[idx] = ll_t
            beta_tox[idx] = b_t

            # Posterior
            log_posts = [log(pi_null) + ll_null[idx],
                         log(pi_charm) + ll_charm[idx],
                         log(pi_tox) + ll_tox[idx]]
            log_max = maximum(log_posts)
            posts = exp.(log_posts .- log_max)
            posts ./= sum(posts)

            pip_null[idx] = posts[1]
            pip_charm[idx] = posts[2]
            pip_tox[idx] = posts[3]
        end

        # M-step
        pi_null = _mean(pip_null)
        pi_charm = _mean(pip_charm)
        pi_tox = _mean(pip_tox)

        w_c = pip_charm ./ max(sum(pip_charm), 1e-10)
        w_t = pip_tox ./ max(sum(pip_tox), 1e-10)
        sigma2_charm = max(sum(w_c .* beta_charm.^2), 0.1)
        sigma2_tox = max(sum(w_t .* beta_tox.^2), 0.1)

        elapsed = time() - t0
        if progress !== nothing
            progress(em, pi_null, pi_charm, pi_tox, elapsed)
        end
    end

    EMResult(pip_null, pip_charm, pip_tox, beta_charm, beta_tox,
             pi_null, pi_charm, pi_tox, sigma2_charm, sigma2_tox,
             charm_shape_doses, tox_shape_doses)
end
