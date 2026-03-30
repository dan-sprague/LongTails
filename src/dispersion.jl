# =============================================================================
# DESeq2 dispersion estimation — faithful port of DESeq2.cpp
#
# Key differences from our previous implementation:
# 1. fitBeta (IRLS) runs SEPARATELY to get μ_hat, then fitDisp optimizes α
# 2. Armijo line search with adaptive step size (not gradient descent)
# 3. log_posterior matches DESeq2's exact parameterization
# 4. CR gradient computed analytically (not finite diff)
# 5. MAP uses the same fitDisp with usePrior=true
# =============================================================================

using LinearAlgebra: qr, cholesky, diag, det, tr, inv, I, Diagonal
using Base.Threads: @threads, nthreads, threadid

# =============================================================================
# DESeq2's log_posterior (matches DESeq2.cpp exactly)
# =============================================================================

"""
    log_posterior(log_α, y, μ, X; usePrior, log_α_prior_mean, log_α_prior_sigmasq, useCR)

Log posterior of dispersion parameter α, matching DESeq2.cpp.
y, μ are vectors for one gene across samples.
"""
function _log_posterior(log_α::Float64, y::Vector{Float64}, μ::Vector{Float64},
                        X::Matrix{Float64};
                        usePrior::Bool=false,
                        log_α_prior_mean::Float64=0.0,
                        log_α_prior_sigmasq::Float64=1.0,
                        useCR::Bool=true)
    α = exp(log_α)
    α_inv = 1.0 / α
    n = length(y)
    p = size(X, 2)

    # NB log-likelihood (DESeq2 parameterization)
    ll = 0.0
    @inbounds for i in 1:n
        ll += _loggamma(y[i] + α_inv) - _loggamma(α_inv) -
              y[i] * log(μ[i] + α_inv) - α_inv * log(1.0 + μ[i] * α)
    end

    # Cox-Reid adjustment: -0.5 * log|det(X'WX)|
    cr = 0.0
    if useCR && p > 0
        w_diag = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            w_diag[i] = 1.0 / (1.0 / μ[i] + α)
        end
        XtWX = zeros(p, p)
        @inbounds for i in 1:n
            for c1 in 1:p
                xw = X[i, c1] * w_diag[i]
                for c2 in c1:p
                    XtWX[c1, c2] += xw * X[i, c2]
                end
            end
        end
        @inbounds for c1 in 1:p
            for c2 in c1+1:p
                XtWX[c2, c1] = XtWX[c1, c2]
            end
        end
        d = det(XtWX)
        cr = d > 0 ? -0.5 * log(d) : 0.0
    end

    # Prior
    prior = usePrior ? -0.5 * (log_α - log_α_prior_mean)^2 / log_α_prior_sigmasq : 0.0

    return ll + cr + prior
end

# =============================================================================
# DESeq2's dlog_posterior (matches DESeq2.cpp exactly)
# =============================================================================

function _dlog_posterior(log_α::Float64, y::Vector{Float64}, μ::Vector{Float64},
                         X::Matrix{Float64};
                         usePrior::Bool=false,
                         log_α_prior_mean::Float64=0.0,
                         log_α_prior_sigmasq::Float64=1.0,
                         useCR::Bool=true)
    α = exp(log_α)
    α_inv = 1.0 / α
    α_inv2 = α_inv * α_inv
    n = length(y)
    p = size(X, 2)

    # dℓ/dα (DESeq2 parameterization)
    dll = 0.0
    @inbounds for i in 1:n
        dll += _digamma(α_inv) + log(1.0 + μ[i] * α) -
               μ[i] * α / (1.0 + μ[i] * α) -
               _digamma(y[i] + α_inv) + y[i] / (μ[i] + α_inv)
    end
    dll *= α_inv2

    # CR gradient: -0.5 * d/dα [log|det(X'WX)|]
    cr = 0.0
    if useCR && p > 0
        w_diag = Vector{Float64}(undef, n)
        dw_diag = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            t = 1.0 / μ[i] + α
            w_diag[i] = 1.0 / t
            dw_diag[i] = -1.0 / (t * t)
        end
        XtWX = zeros(p, p)
        XtdWX = zeros(p, p)
        @inbounds for i in 1:n
            for c1 in 1:p
                for c2 in c1:p
                    XtWX[c1, c2] += X[i, c1] * w_diag[i] * X[i, c2]
                    XtdWX[c1, c2] += X[i, c1] * dw_diag[i] * X[i, c2]
                end
            end
        end
        @inbounds for c1 in 1:p
            for c2 in c1+1:p
                XtWX[c2, c1] = XtWX[c1, c2]
                XtdWX[c2, c1] = XtdWX[c1, c2]
            end
        end
        d = det(XtWX)
        if d > 0
            b_inv = inv(XtWX)
            ddetb = d * tr(b_inv * XtdWX)
            cr = -0.5 * ddetb / d
        end
    end

    # Prior (w.r.t. log α, not α)
    prior = usePrior ? -(log_α - log_α_prior_mean) / log_α_prior_sigmasq : 0.0

    # Return d/d(log α): (dℓ/dα + cr_dα) * α + prior
    return (dll + cr) * α + prior
end

# =============================================================================
# fitBeta: NB GLM via IRLS (matches DESeq2's fitBeta)
# =============================================================================

"""
    fit_mu!(μ_hat, counts_j, X, sf, α; maxiter=25, tol=1e-6)

Fit NB GLM means via IRLS. μ_hat is per-sample fitted mean (WITHOUT sf).
So the model is: E[y_i] = sf_i * μ_hat_i, log(μ_hat_i) = X_i · β.
"""
function _fit_mu!(μ_hat::Vector{Float64}, counts_j::Vector{Float64},
                  X::Matrix{Float64}, sf::Vector{Float64}, α::Float64;
                  maxiter::Int=25, tol::Float64=1e-6)
    n = length(counts_j)
    p = size(X, 2)
    minmu = 0.5

    # Initialize β from log(normalized counts)
    β = zeros(p)
    # Initial guess: intercept = log(mean normalized count)
    s = 0.0
    for i in 1:n
        s += max(counts_j[i] / sf[i], minmu)
    end
    β[1] = log(s / n)

    # Compute initial μ
    @inbounds for i in 1:n
        xb = 0.0
        for j in 1:p
            xb += X[i, j] * β[j]
        end
        μ_hat[i] = max(exp(xb), minmu)
    end

    dev_old = 0.0
    for iter in 1:maxiter
        # Working weights and response
        w = Vector{Float64}(undef, n)
        z = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            mu_sf = μ_hat[i] * sf[i]
            w[i] = mu_sf / (1.0 + α * mu_sf)
            z[i] = log(μ_hat[i]) + (counts_j[i] - mu_sf) / mu_sf
        end

        # Solve weighted least squares: (X'WX)β = X'Wz
        XtWX = zeros(p, p)
        XtWz = zeros(p)
        @inbounds for i in 1:n
            for c1 in 1:p
                xw = X[i, c1] * w[i]
                XtWz[c1] += xw * z[i]
                for c2 in c1:p
                    XtWX[c1, c2] += xw * X[i, c2]
                end
            end
        end
        @inbounds for c1 in 1:p
            for c2 in c1+1:p
                XtWX[c2, c1] = XtWX[c1, c2]
            end
        end

        β_new = XtWX \ XtWz

        # Check for divergence
        any(abs.(β_new) .> 30.0) && break

        # Update μ
        @inbounds for i in 1:n
            xb = 0.0
            for j in 1:p
                xb += X[i, j] * β_new[j]
            end
            μ_hat[i] = max(exp(xb), minmu)
        end

        # Deviance
        dev = 0.0
        @inbounds for i in 1:n
            mu_sf = μ_hat[i] * sf[i]
            dev += -2.0 * nb_logpmf(counts_j[i], mu_sf, α)
        end

        conv = abs(dev - dev_old) / (abs(dev) + 0.1)
        isnan(conv) && break
        iter > 1 && conv < tol && break
        dev_old = dev
        β .= β_new
    end
end

# =============================================================================
# fitDisp: Armijo line search on log(α) (matches DESeq2.cpp)
# =============================================================================

"""
    fit_dispersion_gene(counts_j, X, sf, α_init, μ_hat;
                        usePrior=false, log_α_prior_mean=0.0, log_α_prior_sigmasq=1.0,
                        kappa_0=1.0, maxiter=100)

Optimize dispersion via Armijo line search, matching DESeq2's fitDisp.
μ_hat should be pre-computed via IRLS (not refit inside).
"""
function fit_dispersion_gene(counts_j::Vector{Float64}, X::Matrix{Float64},
                             sf::Vector{Float64}, α_init::Float64,
                             μ_hat::Vector{Float64};
                             usePrior::Bool=false,
                             log_α_prior_mean::Float64=0.0,
                             log_α_prior_sigmasq::Float64=1.0,
                             kappa_0::Float64=1.0,
                             maxiter::Int=100)
    n = length(counts_j)

    # μ for log_posterior is μ_hat * sf (the full expected count)
    mu_full = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        mu_full[i] = max(μ_hat[i] * sf[i], 1e-10)
    end

    log_α = log(max(α_init, 1e-8))
    ε = 1e-4  # Armijo parameter

    lp = _log_posterior(log_α, counts_j, mu_full, X;
                         usePrior=usePrior, log_α_prior_mean=log_α_prior_mean,
                         log_α_prior_sigmasq=log_α_prior_sigmasq)
    dlp = _dlog_posterior(log_α, counts_j, mu_full, X;
                           usePrior=usePrior, log_α_prior_mean=log_α_prior_mean,
                           log_α_prior_sigmasq=log_α_prior_sigmasq)

    kappa = kappa_0
    n_accept = 0

    for t in 1:maxiter
        a_propose = log_α + kappa * dlp

        # Clamp proposal
        if a_propose < -30.0
            kappa = (-30.0 - log_α) / dlp
        end
        if a_propose > 10.0
            kappa = (10.0 - log_α) / dlp
        end

        # Armijo condition: θ(κ) ≤ θ̂(κ)
        θ_kappa = -_log_posterior(log_α + kappa * dlp, counts_j, mu_full, X;
                                   usePrior=usePrior, log_α_prior_mean=log_α_prior_mean,
                                   log_α_prior_sigmasq=log_α_prior_sigmasq)
        θ_hat_kappa = -lp - kappa * ε * dlp^2

        if θ_kappa <= θ_hat_kappa
            n_accept += 1
            log_α = log_α + kappa * dlp
            lpnew = _log_posterior(log_α, counts_j, mu_full, X;
                                    usePrior=usePrior, log_α_prior_mean=log_α_prior_mean,
                                    log_α_prior_sigmasq=log_α_prior_sigmasq)

            change = lpnew - lp
            change < 1e-6 && break
            log_α < -30.0 && break

            lp = lpnew
            dlp = _dlog_posterior(log_α, counts_j, mu_full, X;
                                   usePrior=usePrior, log_α_prior_mean=log_α_prior_mean,
                                   log_α_prior_sigmasq=log_α_prior_sigmasq)

            kappa = min(kappa * 1.1, kappa_0)
            if n_accept % 5 == 0
                kappa /= 2.0
            end
        else
            kappa /= 2.0
        end
    end

    return exp(log_α)
end

# =============================================================================
# Step 1: Method-of-moments initialization
# =============================================================================

function dispersion_mom(K::Matrix{<:Real}, sf::Vector{Float64})
    n_samples, n_genes = size(K)
    α = Vector{Float64}(undef, n_genes)
    @inbounds for j in 1:n_genes
        s = 0.0
        for i in 1:n_samples
            s += K[i, j] / sf[i]
        end
        μ = s / n_samples
        v = 0.0
        for i in 1:n_samples
            d = K[i, j] / sf[i] - μ
            v += d * d
        end
        v /= max(n_samples - 1, 1)
        α[j] = clamp((v - μ) / max(μ * μ, 1e-10), 1e-8, 100.0)
    end
    return α
end

# =============================================================================
# Step 2: Gene-wise MLE (threaded)
# =============================================================================

function estimate_dispersions_gene(K::Matrix{Float64}, X::Matrix{Float64},
                                   sf::Vector{Float64}, α_init::Vector{Float64})
    n_samples, n_genes = size(K)
    α_mle = Vector{Float64}(undef, n_genes)
    counts_cols = [K[:, j] for j in 1:n_genes]

    @threads for j in 1:n_genes
        # First fit μ via IRLS at initial α
        μ_hat = Vector{Float64}(undef, n_samples)
        _fit_mu!(μ_hat, counts_cols[j], X, sf, α_init[j])
        # Then optimize α with μ_hat fixed
        α_mle[j] = fit_dispersion_gene(counts_cols[j], X, sf, α_init[j], μ_hat;
                                        usePrior=false)
    end
    return α_mle
end

# =============================================================================
# Step 3: Dispersion trend via gamma IRLS
# =============================================================================

function fit_dispersion_trend(α_mle::Vector{Float64}, baseMeans::Vector{Float64};
                              maxiter::Int=100, tol::Float64=1e-6)
    n = length(α_mle)
    good = trues(n)

    Xtr = Matrix{Float64}(undef, n, 2)
    @inbounds for i in 1:n
        Xtr[i, 1] = 1.0
        Xtr[i, 2] = 1.0 / max(baseMeans[i], 1e-6)
    end

    β = [0.1, 1.0]

    for iter in 1:maxiter
        X_sub = Xtr[good, :]
        y_sub = α_mle[good]

        η = X_sub * β
        μ_fit = max.(η, 1e-6)
        w = 1.0 ./ (μ_fit .^ 2)
        z = η .+ (y_sub .- μ_fit)

        β_new = (X_sub' * (w .* X_sub)) \ (X_sub' * (w .* z))
        any(β_new .<= 0) && break

        fitted_all = Xtr * β_new
        @inbounds for i in 1:n
            ratio = fitted_all[i] / max(α_mle[i], 1e-10)
            if ratio < 1e-4 || ratio > 15.0
                good[i] = false
            end
        end

        ss = sum((log(β_new[k]) - log(β[k]))^2 for k in 1:2)
        β = β_new
        ss < tol && break
    end

    return β[1], β[2], good
end

@inline dispersion_trend(μ::Float64, a0::Float64, a1::Float64) = a1 / max(μ, 1e-6) + a0

# =============================================================================
# Step 4: MAP shrinkage (uses same fitDisp with usePrior=true)
# =============================================================================

function estimate_dispersions_map(α_mle::Vector{Float64}, baseMeans::Vector{Float64},
                                  a0::Float64, a1::Float64,
                                  X::Matrix{Float64}, K::Matrix{Float64},
                                  sf::Vector{Float64};
                                  maxiter::Int=100)
    n_samples = size(K, 1)
    n_genes = length(α_mle)

    # Estimate prior variance using MAD (robust to outliers, matching DESeq2)
    # DESeq2 uses an adjusted profile likelihood, but MAD² is a good approximation
    log_resid = Float64[]
    for j in 1:n_genes
        α_tr = dispersion_trend(baseMeans[j], a0, a1)
        r = log(α_mle[j]) - log(α_tr)
        if isfinite(r) && abs(r) < 10.0
            push!(log_resid, r)
        end
    end
    mad_val = _mad(log_resid)
    σ²_prior = max(mad_val^2, 0.25)

    α_map = Vector{Float64}(undef, n_genes)
    counts_cols = [K[:, j] for j in 1:n_genes]

    @threads for j in 1:n_genes
        α_tr = dispersion_trend(baseMeans[j], a0, a1)
        log_α_prior = log(α_tr)

        # Fit μ at MLE dispersion
        μ_hat = Vector{Float64}(undef, n_samples)
        _fit_mu!(μ_hat, counts_cols[j], X, sf, α_mle[j])

        # MAP: same optimizer but with prior
        α_map[j] = fit_dispersion_gene(counts_cols[j], X, sf, α_mle[j], μ_hat;
                                        usePrior=true,
                                        log_α_prior_mean=log_α_prior,
                                        log_α_prior_sigmasq=σ²_prior)
    end

    return α_map, σ²_prior
end

function var_manual(x::Vector{Float64})
    n = length(x)
    n <= 1 && return 0.0
    m = sum(x) / n
    sum((xi - m)^2 for xi in x) / (n - 1)
end

# =============================================================================
# Step 5: Outlier detection
# =============================================================================

function flag_outliers(α_mle::Vector{Float64}, α_map::Vector{Float64},
                       baseMeans::Vector{Float64}, a0::Float64, a1::Float64;
                       threshold::Float64=2.0)
    n = length(α_mle)
    α_final = copy(α_map)
    outlier = falses(n)
    @inbounds for j in 1:n
        α_tr = dispersion_trend(baseMeans[j], a0, a1)
        if abs(log(α_mle[j]) - log(α_tr)) > threshold
            α_final[j] = α_mle[j]
            outlier[j] = true
        end
    end
    return α_final, outlier
end

# =============================================================================
# Full pipeline
# =============================================================================

function estimate_dispersions(K::Matrix{Float64}, X::Matrix{Float64},
                              sf::Vector{Float64})
    n_samples, n_genes = size(K)

    baseMeans = Vector{Float64}(undef, n_genes)
    @inbounds for j in 1:n_genes
        s = 0.0
        for i in 1:n_samples
            s += K[i, j] / sf[i]
        end
        baseMeans[j] = s / n_samples
    end

    α_mom = dispersion_mom(round.(Int, K), sf)
    α_mle = estimate_dispersions_gene(K, X, sf, α_mom)

    a0, a1, trend_good = fit_dispersion_trend(α_mle, baseMeans)

    α_map, σ²_prior = estimate_dispersions_map(α_mle, baseMeans, a0, a1, X, K, sf)

    α_final, outliers = flag_outliers(α_mle, α_map, baseMeans, a0, a1)

    return (; α_final, baseMeans, α_mle, α_map, a0, a1, outliers, σ²_prior)
end
