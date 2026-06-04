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

using LinearAlgebra: qr, cholesky, diag, det, tr, inv, I, Diagonal, Symmetric
using Base.Threads: @threads, nthreads, threadid, maxthreadid

# =============================================================================
# Preallocated per-thread scratch + in-place small-matrix linear algebra
#
# The per-gene optimizers evaluate the log-posterior and its gradient many times,
# each needing a p×p Cox-Reid matrix factorization. To keep those evaluations
# allocation-free we hand the work preallocated buffers and use hand-rolled
# Cholesky / triangular solves (p is small — 2..~12 — so this is also faster than
# the generic BLAS/LAPACK paths, which copy and pivot).
# =============================================================================

struct DispScratch
    A::Matrix{Float64}        # p×p   X'WX
    dA::Matrix{Float64}       # p×p   X'(dW)X
    L::Matrix{Float64}        # p×p   Cholesky factor
    v1::Vector{Float64}       # p     solve workspace
    v2::Vector{Float64}       # p     solve workspace
    mu_hat::Vector{Float64}   # n     per-sample fitted mean (no size factor)
    mu_full::Vector{Float64}  # n     μ_hat * sf
    w::Vector{Float64}        # n     IRLS working weights
    z::Vector{Float64}        # n     IRLS working response
    rhs::Vector{Float64}      # p     X'Wz
    beta::Vector{Float64}     # p     current GLM coefficients
end

DispScratch(n::Int, p::Int) = DispScratch(
    zeros(p, p), zeros(p, p), zeros(p, p), zeros(p), zeros(p),
    zeros(n), zeros(n), zeros(n), zeros(n), zeros(p), zeros(p))

# In-place lower Cholesky of the SPD matrix in A (full symmetric), factor into L.
# Returns log|det(A)| = 2·Σ log L_ii, or NaN if A is not positive definite.
@inline function _chol_logdet!(L::Matrix{Float64}, A::Matrix{Float64}, p::Int)
    ld = 0.0
    @inbounds for j in 1:p
        s = A[j, j]
        for k in 1:j-1
            s -= L[j, k] * L[j, k]
        end
        s <= 0.0 && return NaN
        Ljj = sqrt(s)
        L[j, j] = Ljj
        ld += log(Ljj)
        invLjj = 1.0 / Ljj
        for i in j+1:p
            t = A[i, j]
            for k in 1:j-1
                t -= L[i, k] * L[j, k]
            end
            L[i, j] = t * invLjj
        end
    end
    return 2.0 * ld
end

# tr(A⁻¹ B) given the lower Cholesky factor L of A (A = L Lᵀ). Solves A x = B[:,col]
# for each column and accumulates x[col]. Uses v1 (forward) and v2 (back) as workspace.
@inline function _trace_Ainv_B!(L::Matrix{Float64}, B::Matrix{Float64},
                                v1::Vector{Float64}, v2::Vector{Float64}, p::Int)
    trace = 0.0
    @inbounds for col in 1:p
        for i in 1:p              # forward: L y = b
            s = B[i, col]
            for k in 1:i-1
                s -= L[i, k] * v1[k]
            end
            v1[i] = s / L[i, i]
        end
        for i in p:-1:1           # back: Lᵀ x = y
            s = v1[i]
            for k in i+1:p
                s -= L[k, i] * v2[k]
            end
            v2[i] = s / L[i, i]
        end
        trace += v2[col]
    end
    return trace
end

# Solve A x = b in place into x, given lower Cholesky factor L of A. yt is workspace.
@inline function _chol_solve!(x::Vector{Float64}, L::Matrix{Float64}, b::Vector{Float64},
                              yt::Vector{Float64}, p::Int)
    @inbounds for i in 1:p
        s = b[i]
        for k in 1:i-1
            s -= L[i, k] * yt[k]
        end
        yt[i] = s / L[i, i]
    end
    @inbounds for i in p:-1:1
        s = yt[i]
        for k in i+1:p
            s -= L[k, i] * x[k]
        end
        x[i] = s / L[i, i]
    end
    return x
end

# =============================================================================
# DESeq2's log_posterior (matches DESeq2.cpp exactly)
# =============================================================================

"""
    log_posterior(log_α, y, μ, X; usePrior, log_α_prior_mean, log_α_prior_sigmasq, useCR)

Log posterior of dispersion parameter α, matching DESeq2.cpp.
y, μ are vectors for one gene across samples.
"""
function _log_posterior(log_α::Float64, y::AbstractVector{<:Real}, μ::AbstractVector{Float64},
                        X::Matrix{Float64}, s::DispScratch;
                        usePrior::Bool=false,
                        log_α_prior_mean::Float64=0.0,
                        log_α_prior_sigmasq::Float64=1.0,
                        useCR::Bool=true)
    α = exp(log_α)
    α_inv = 1.0 / α
    n = length(y)
    p = size(X, 2)

    # NB log-likelihood (DESeq2 parameterization). loggamma(α_inv) is constant across
    # samples — hoist it out of the loop instead of recomputing n times.
    lg_αinv = _loggamma(α_inv)
    ll = 0.0
    @inbounds for i in 1:n
        ll += _loggamma(y[i] + α_inv) - lg_αinv -
              y[i] * log(μ[i] + α_inv) - α_inv * log1p(μ[i] * α)
    end

    # Cox-Reid adjustment: -0.5·log|det(X'WX)|. Accumulate X'WX into scratch with
    # w_i = 1/(1/μ_i + α) inline, then take the log-det via in-place Cholesky.
    cr = 0.0
    if useCR && p > 0
        A = s.A
        @inbounds for c in eachindex(A)
            A[c] = 0.0
        end
        @inbounds for i in 1:n
            wi = 1.0 / (1.0 / μ[i] + α)
            for c1 in 1:p
                xw = X[i, c1] * wi
                for c2 in c1:p
                    A[c1, c2] += xw * X[i, c2]
                end
            end
        end
        @inbounds for c1 in 1:p, c2 in c1+1:p
            A[c2, c1] = A[c1, c2]
        end
        ld = _chol_logdet!(s.L, A, p)
        cr = isnan(ld) ? 0.0 : -0.5 * ld
    end

    # Prior
    prior = usePrior ? -0.5 * (log_α - log_α_prior_mean)^2 / log_α_prior_sigmasq : 0.0

    return ll + cr + prior
end

# =============================================================================
# DESeq2's dlog_posterior (matches DESeq2.cpp exactly)
# =============================================================================

function _dlog_posterior(log_α::Float64, y::AbstractVector{<:Real}, μ::AbstractVector{Float64},
                         X::Matrix{Float64}, s::DispScratch;
                         usePrior::Bool=false,
                         log_α_prior_mean::Float64=0.0,
                         log_α_prior_sigmasq::Float64=1.0,
                         useCR::Bool=true)
    α = exp(log_α)
    α_inv = 1.0 / α
    α_inv2 = α_inv * α_inv
    n = length(y)
    p = size(X, 2)

    # dℓ/dα (DESeq2 parameterization). digamma(α_inv) is constant across samples.
    dg_αinv = _digamma(α_inv)
    dll = 0.0
    @inbounds for i in 1:n
        mα = μ[i] * α
        dll += dg_αinv + log1p(mα) - mα / (1.0 + mα) -
               _digamma(y[i] + α_inv) + y[i] / (μ[i] + α_inv)
    end
    dll *= α_inv2

    # CR gradient: -0.5·d/dα log|det(X'WX)| = -0.5·tr((X'WX)⁻¹ X'(dW)X).
    cr = 0.0
    if useCR && p > 0
        A = s.A
        dA = s.dA
        @inbounds for c in eachindex(A)
            A[c] = 0.0
            dA[c] = 0.0
        end
        @inbounds for i in 1:n
            t = 1.0 / μ[i] + α
            wi = 1.0 / t
            dwi = -1.0 / (t * t)
            for c1 in 1:p
                xw = X[i, c1] * wi
                xdw = X[i, c1] * dwi
                for c2 in c1:p
                    A[c1, c2] += xw * X[i, c2]
                    dA[c1, c2] += xdw * X[i, c2]
                end
            end
        end
        @inbounds for c1 in 1:p, c2 in c1+1:p
            A[c2, c1] = A[c1, c2]
            dA[c2, c1] = dA[c1, c2]
        end
        ld = _chol_logdet!(s.L, A, p)
        if !isnan(ld)
            cr = -0.5 * _trace_Ainv_B!(s.L, dA, s.v1, s.v2, p)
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
    _fit_mu!(counts_j, X, sf, α, s::DispScratch; maxiter=25, tol=1e-6)

Fit NB GLM means via IRLS into `s.mu_hat` (per-sample fitted mean, WITHOUT sf):
`E[y_i] = sf_i · s.mu_hat_i`, `log(s.mu_hat_i) = X_i · β`. Allocation-free — all
workspace comes from the scratch `s`.
"""
function _fit_mu!(counts_j::AbstractVector{<:Real}, X::Matrix{Float64},
                  sf::Vector{Float64}, α::Float64, s::DispScratch;
                  maxiter::Int=25, tol::Float64=1e-6)
    n = length(counts_j)
    p = size(X, 2)
    minmu = 0.5
    μ_hat = s.mu_hat; w = s.w; z = s.z; A = s.A; rhs = s.rhs; β = s.beta

    # Initialize: intercept = log(mean normalized count), other coefs 0.
    fill!(β, 0.0)
    acc = 0.0
    @inbounds for i in 1:n
        acc += max(counts_j[i] / sf[i], minmu)
    end
    β[1] = log(acc / n)
    @inbounds for i in 1:n
        xb = 0.0
        for j in 1:p
            xb += X[i, j] * β[j]
        end
        μ_hat[i] = max(exp(xb), minmu)
    end

    # Constant part of the NB deviance (α, counts fixed within this fit) — the
    # loggamma terms do not depend on μ, so compute them once instead of per iteration.
    ϕ = 1.0 / α
    lg_ϕ = _loggamma(ϕ)
    ll_const = 0.0
    @inbounds for i in 1:n
        ll_const += _loggamma(counts_j[i] + ϕ) - _loggamma(counts_j[i] + 1.0) - lg_ϕ
    end

    dev_old = 0.0
    for iter in 1:maxiter
        @inbounds for i in 1:n
            mu_sf = μ_hat[i] * sf[i]
            w[i] = mu_sf / (1.0 + α * mu_sf)
            z[i] = log(μ_hat[i]) + (counts_j[i] - mu_sf) / mu_sf
        end

        # (X'WX) β = X'Wz, accumulated in place
        @inbounds for c in eachindex(A)
            A[c] = 0.0
        end
        fill!(rhs, 0.0)
        @inbounds for i in 1:n
            wi = w[i]
            for c1 in 1:p
                xw = X[i, c1] * wi
                rhs[c1] += xw * z[i]
                for c2 in c1:p
                    A[c1, c2] += xw * X[i, c2]
                end
            end
        end
        @inbounds for c1 in 1:p, c2 in c1+1:p
            A[c2, c1] = A[c1, c2]
        end

        isnan(_chol_logdet!(s.L, A, p)) && break   # X'WX not PD → keep current β
        _chol_solve!(s.v2, s.L, rhs, s.v1, p)       # β_new → s.v2

        diverged = false
        @inbounds for j in 1:p
            if abs(s.v2[j]) > 30.0
                diverged = true; break
            end
        end
        diverged && break

        @inbounds for i in 1:n
            xb = 0.0
            for j in 1:p
                xb += X[i, j] * s.v2[j]
            end
            μ_hat[i] = max(exp(xb), minmu)
        end

        # Deviance = -2·loglik; only the μ-dependent part is recomputed.
        dev_var = 0.0
        @inbounds for i in 1:n
            mu_sf = μ_hat[i] * sf[i]
            pp = ϕ / (ϕ + mu_sf)
            dev_var += ϕ * log(pp) + counts_j[i] * log1p(-pp)
        end
        dev = -2.0 * (ll_const + dev_var)

        conv = abs(dev - dev_old) / (abs(dev) + 0.1)
        isnan(conv) && break
        iter > 1 && conv < tol && break
        dev_old = dev
        @inbounds for j in 1:p
            β[j] = s.v2[j]
        end
    end
    return nothing
end

# =============================================================================
# fitDisp: Armijo line search on log(α) (matches DESeq2.cpp)
# =============================================================================

"""
    fit_dispersion_gene(counts_j, X, sf, α_init, s::DispScratch;
                        usePrior=false, log_α_prior_mean=0.0, log_α_prior_sigmasq=1.0,
                        kappa_0=1.0, maxiter=100)

Optimize dispersion via Armijo line search, matching DESeq2's fitDisp. Reads the
pre-fitted means from `s.mu_hat` (call `_fit_mu!` first). Allocation-free — the
Cox-Reid workspace comes from `s`. Returns `(α, initial_lp, final_lp)`.
"""
function fit_dispersion_gene(counts_j::AbstractVector{<:Real}, X::Matrix{Float64},
                             sf::Vector{Float64}, α_init::Float64, s::DispScratch;
                             usePrior::Bool=false,
                             log_α_prior_mean::Float64=0.0,
                             log_α_prior_sigmasq::Float64=1.0,
                             kappa_0::Float64=1.0,
                             maxiter::Int=100)
    n = length(counts_j)

    # μ for log_posterior is μ_hat * sf (the full expected count)
    mu_full = s.mu_full
    @inbounds for i in 1:n
        mu_full[i] = max(s.mu_hat[i] * sf[i], 1e-10)
    end

    log_α = log(max(α_init, 1e-8))
    ε = 1e-4  # Armijo parameter

    lp = _log_posterior(log_α, counts_j, mu_full, X, s;
                        usePrior=usePrior, log_α_prior_mean=log_α_prior_mean,
                        log_α_prior_sigmasq=log_α_prior_sigmasq)
    initial_lp = lp
    dlp = _dlog_posterior(log_α, counts_j, mu_full, X, s;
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

        # Armijo condition: θ(κ) ≤ θ̂(κ). lp_trial is the log-posterior at the
        # proposed point; on acceptance it IS the new lp (no recomputation needed).
        lp_trial = _log_posterior(log_α + kappa * dlp, counts_j, mu_full, X, s;
                                  usePrior=usePrior, log_α_prior_mean=log_α_prior_mean,
                                  log_α_prior_sigmasq=log_α_prior_sigmasq)
        θ_kappa = -lp_trial
        θ_hat_kappa = -lp - kappa * ε * dlp^2

        if θ_kappa <= θ_hat_kappa
            n_accept += 1
            log_α = log_α + kappa * dlp

            # change is measured against the pre-step lp; on break lp is left as-is
            # (matches the original control flow that the DESeq2 validation was run against).
            change = lp_trial - lp
            change < 1e-6 && break
            log_α < -30.0 && break

            lp = lp_trial
            dlp = _dlog_posterior(log_α, counts_j, mu_full, X, s;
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

    return exp(log_α), initial_lp, lp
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

"""
    _init_dispersion(K, X, sf, baseMeans, baseVars; minDisp, maxDisp)

DESeq2's gene-wise dispersion initialization: `pmin(roughDispEstimate, momentsDispEstimate)`,
bounded to [minDisp, maxDisp] (DESeq2 core.R `estimateDispersionsGeneEst`).

- roughDispEstimate (core.R:2442): OLS fit μ of normalized counts on the design (floored
  at 1), then `rowSums(((y-μ)^2 - μ)/μ^2) / (m-p)`.
- momentsDispEstimate (core.R:2459): `(baseVar - x̄·baseMean)/baseMean^2` with `x̄ = mean(1/sf)`.
"""
function _init_dispersion(K::Matrix{Float64}, X::Matrix{Float64}, sf::Vector{Float64},
                          baseMeans::Vector{Float64}, baseVars::Vector{Float64};
                          minDisp::Float64=1e-8, maxDisp::Float64=10.0)
    n_samples, n_genes = size(K)
    p = size(X, 2)

    # normalized counts (samples x genes)
    Knorm = similar(K)
    @inbounds for j in 1:n_genes, i in 1:n_samples
        Knorm[i, j] = K[i, j] / sf[i]
    end

    # rough estimate via OLS hat matrix H = X (X'X)^{-1} X'  (μ = H * Knorm)
    H = X * (Symmetric(X' * X) \ X')          # n_samples x n_samples
    Mu = H * Knorm                             # samples x genes (OLS fitted means)
    rough = Vector{Float64}(undef, n_genes)
    xim = sum(1.0 ./ sf) / n_samples           # mean(1/sf)
    moments = Vector{Float64}(undef, n_genes)
    @inbounds for j in 1:n_genes
        s = 0.0
        for i in 1:n_samples
            μ = max(Mu[i, j], 1.0)
            d = Knorm[i, j] - μ
            s += (d * d - μ) / (μ * μ)
        end
        rough[j] = max(s / (n_samples - p), 0.0)
        moments[j] = (baseVars[j] - xim * baseMeans[j]) / max(baseMeans[j]^2, 1e-10)
    end

    α0 = Vector{Float64}(undef, n_genes)
    @inbounds for j in 1:n_genes
        α0[j] = clamp(min(rough[j], moments[j]), minDisp, maxDisp)
    end
    return α0
end

# =============================================================================
# Step 2: Gene-wise MLE (threaded)
# =============================================================================

function estimate_dispersions_gene(K::Matrix{Float64}, X::Matrix{Float64},
                                   sf::Vector{Float64}, α_init::Vector{Float64};
                                   minDisp::Float64=1e-8, maxDisp::Float64=10.0)
    n_samples, n_genes = size(K)
    p = size(X, 2)
    α_mle = Vector{Float64}(undef, n_genes)
    scratch = [DispScratch(n_samples, p) for _ in 1:maxthreadid()]

    @threads :static for j in 1:n_genes
        s = scratch[threadid()]
        cj = view(K, :, j)                         # contiguous column view, no copy
        _fit_mu!(cj, X, sf, α_init[j], s)          # writes s.mu_hat
        α, lp0, lp1 = fit_dispersion_gene(cj, X, sf, α_init[j], s; usePrior=false)
        # DESeq2 (core.R:828-831): if the posterior did not increase by more than
        # one millionth, keep the initial (method-of-moments) estimate.
        if lp1 < lp0 + abs(lp0) / 1e6
            α = α_init[j]
        end
        α_mle[j] = clamp(α, minDisp, maxDisp)
    end
    return α_mle
end

# =============================================================================
# Step 3: Dispersion trend via gamma IRLS
# =============================================================================

# Gamma GLM with identity link via IRLS (matches R's glm(family=Gamma(link="identity"))).
# Design columns: [1, 1/mean]. For identity link g'(μ)=1, V(μ)=μ², so working
# weight = 1/μ² and working response z = η + (y - μ).
function _gamma_identity_glm(means::Vector{Float64}, disps::Vector{Float64},
                             β0::Vector{Float64}; maxiter::Int=50, tol::Float64=1e-8)
    n = length(means)
    Xg = Matrix{Float64}(undef, n, 2)
    @inbounds for i in 1:n
        Xg[i, 1] = 1.0
        Xg[i, 2] = 1.0 / means[i]
    end
    β = copy(β0)
    for _ in 1:maxiter
        η = Xg * β
        μ = max.(η, 1e-6)
        w = 1.0 ./ (μ .^ 2)
        z = η .+ (disps .- μ)
        β_new = (Xg' * (w .* Xg)) \ (Xg' * (w .* z))
        if maximum(abs.(β_new .- β)) < tol
            β = β_new
            break
        end
        β = β_new
    end
    return β
end

"""
    fit_dispersion_trend(α_mle, baseMeans; minDisp=1e-8, maxiter=10)

Parametric mean-dispersion trend `α(μ) = a0 + a1/μ`, a faithful port of DESeq2's
`parametricDispersionFit` (core.R:2186). Only genes with `dispGeneEst > 100·minDisp`
are used (`useForFit`); each outer iteration recomputes the `good` mask freshly from
the current coefficients (residual in (1e-4, 15)) and refits a Gamma identity-link GLM
to convergence. Returns `(a0, a1, useForFit)`.
"""
function fit_dispersion_trend(α_mle::Vector{Float64}, baseMeans::Vector{Float64};
                              minDisp::Float64=1e-8, maxiter::Int=10)
    useForFit = α_mle .> 100 * minDisp
    means = baseMeans[useForFit]
    disps = α_mle[useForFit]

    coefs = [0.1, 1.0]
    for _ in 1:maxiter
        resid = disps ./ (coefs[1] .+ coefs[2] ./ means)
        good = (resid .> 1e-4) .& (resid .< 15.0)
        sum(good) < 2 && break
        coefs_new = _gamma_identity_glm(means[good], disps[good], coefs)
        all(coefs_new .> 0) || break
        converged = sum((log(coefs_new[k] / coefs[k]))^2 for k in 1:2) < 1e-6
        coefs = coefs_new
        converged && break
    end

    return coefs[1], coefs[2], useForFit
end

@inline dispersion_trend(μ::Float64, a0::Float64, a1::Float64) = a1 / max(μ, 1e-6) + a0

# =============================================================================
# Step 4: MAP shrinkage (uses same fitDisp with usePrior=true)
# =============================================================================

# Prior variance of the log-dispersions: MAD² of residuals around the trend (R's mad
# scales by 1.4826) minus the expected sampling variance trigamma((m-p)/2), floored at
# 0.25 (DESeq2 estimateDispersionsPriorVar). Returns (σ²_prior, varLogDispEsts).
function _prior_variance(α_mle::Vector{Float64}, baseMeans::Vector{Float64},
                         a0::Float64, a1::Float64, m::Int, p::Int; minDisp::Float64=1e-8)
    log_resid = Float64[]
    for j in eachindex(α_mle)
        α_tr = dispersion_trend(baseMeans[j], a0, a1)
        r = log(α_mle[j]) - log(α_tr)
        (α_mle[j] >= 100 * minDisp && isfinite(r)) && push!(log_resid, r)
    end
    varLogDispEsts = isempty(log_resid) ? 0.25 : (1.4826 * _mad(log_resid))^2
    σ²_prior = m > p ? max(varLogDispEsts - _trigamma((m - p) / 2), 0.25) : varLogDispEsts
    return σ²_prior, varLogDispEsts
end

function estimate_dispersions_map(α_mle::Vector{Float64}, baseMeans::Vector{Float64},
                                  a0::Float64, a1::Float64,
                                  X::Matrix{Float64}, K::Matrix{Float64},
                                  sf::Vector{Float64};
                                  minDisp::Float64=1e-8, maxDisp::Float64=10.0,
                                  maxiter::Int=100)
    n_samples = size(K, 1)
    n_genes = length(α_mle)
    p = size(X, 2)

    σ²_prior, varLogDispEsts = _prior_variance(α_mle, baseMeans, a0, a1, n_samples, p; minDisp=minDisp)

    α_map = Vector{Float64}(undef, n_genes)
    scratch = [DispScratch(n_samples, p) for _ in 1:maxthreadid()]

    @threads :static for j in 1:n_genes
        s = scratch[threadid()]
        cj = view(K, :, j)
        α_tr = dispersion_trend(baseMeans[j], a0, a1)
        log_α_prior = log(α_tr)

        # Start at the gene estimate unless it is >1 order of magnitude below the
        # trend, then start at the trend (DESeq2 core.R:1020-1022).
        dispInit = α_mle[j] > 0.1 * α_tr ? α_mle[j] : α_tr

        # Fit μ at the gene-wise dispersion (DESeq2 reuses the gene-est μ)
        _fit_mu!(cj, X, sf, α_mle[j], s)

        # MAP: same optimizer, prior centered on the trend with variance σ²_prior
        α, _, _ = fit_dispersion_gene(cj, X, sf, dispInit, s;
                                      usePrior=true,
                                      log_α_prior_mean=log_α_prior,
                                      log_α_prior_sigmasq=σ²_prior)
        α_map[j] = clamp(α, minDisp, maxDisp)
    end

    return α_map, σ²_prior, varLogDispEsts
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
                       baseMeans::Vector{Float64}, a0::Float64, a1::Float64,
                       varLogDispEsts::Float64; outlierSD::Float64=2.0)
    n = length(α_mle)
    α_final = copy(α_map)
    outlier = falses(n)
    cutoff = outlierSD * sqrt(varLogDispEsts)
    # One-sided: only gene-wise estimates ABOVE the fit by outlierSD standard
    # deviations are treated as outliers, and keep their gene-wise value
    # (DESeq2 core.R:1112-1116).
    @inbounds for j in 1:n
        α_tr = dispersion_trend(baseMeans[j], a0, a1)
        if log(α_mle[j]) - log(α_tr) > cutoff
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
                              sf::Vector{Float64};
                              minDisp::Float64=1e-8, fitType::Symbol=:parametric)
    n_samples, n_genes = size(K)
    p = size(X, 2)
    size(X, 1) == n_samples ||
        error("design matrix rows ($(size(X,1))) ≠ number of samples ($n_samples)")
    fitType in (:parametric, :glmgampoi) ||
        error("unknown fitType $fitType (use :parametric or :glmgampoi)")
    _check_counts(K)
    _check_design(X)
    _check_sizefactors(sf, n_samples)
    maxDisp = max(10.0, Float64(n_samples))   # DESeq2: max(10, ncol)

    baseMeans = Vector{Float64}(undef, n_genes)
    baseVars = Vector{Float64}(undef, n_genes)
    @inbounds for j in 1:n_genes
        s = 0.0
        for i in 1:n_samples
            s += K[i, j] / sf[i]
        end
        m = s / n_samples
        baseMeans[j] = m
        v = 0.0
        for i in 1:n_samples
            d = K[i, j] / sf[i] - m
            v += d * d
        end
        baseVars[j] = v / max(n_samples - 1, 1)
    end

    α_init = _init_dispersion(K, X, sf, baseMeans, baseVars; minDisp=minDisp, maxDisp=maxDisp)
    α_mle = estimate_dispersions_gene(K, X, sf, α_init; minDisp=minDisp, maxDisp=maxDisp)

    # Parametric trend (always computed: cheap, and used by Cook's-replacement refits).
    a0, a1, trend_good = fit_dispersion_trend(α_mle, baseMeans; minDisp=minDisp)

    if fitType === :glmgampoi
        α_final, _ = _dispersions_glmgampoi(α_mle, baseMeans, n_samples, p;
                                            minDisp=minDisp, maxDisp=maxDisp)
        σ²_prior, varLogDispEsts = _prior_variance(α_mle, baseMeans, a0, a1, n_samples, p; minDisp=minDisp)
        return (; α_final, baseMeans, α_mle, α_map=α_final, a0, a1,
                outliers=falses(n_genes), σ²_prior, varLogDispEsts)
    end

    α_map, σ²_prior, varLogDispEsts =
        estimate_dispersions_map(α_mle, baseMeans, a0, a1, X, K, sf;
                                 minDisp=minDisp, maxDisp=maxDisp)

    α_final, outliers = flag_outliers(α_mle, α_map, baseMeans, a0, a1, varLogDispEsts)

    return (; α_final, baseMeans, α_mle, α_map, a0, a1, outliers, σ²_prior, varLogDispEsts)
end
