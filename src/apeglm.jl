# =============================================================================
# apeGLM LFC shrinkage (Zhu, Ibrahim, Love 2019), ported from the apeglm R package
# and DESeq2's lfcShrink(type="apeglm").
#
# For the contrast coefficient, a heavy-tailed Cauchy prior (Student-t, df=1) with
# an adaptively estimated scale shrinks the log-fold change; the other coefficients
# carry a wide Normal(0, 15²) prior (≈ unpenalized). Per gene we maximize the joint
# NB-GLM posterior and report the MAP coefficient (shrunken LFC) and its Laplace
# posterior SD. Dispersion and size factors are held at the DESeq2/Wald values.
# =============================================================================

# Efron–Morris adaptive prior variance (apeglm priorVar.R): solve Â(A) = A, where
# Â(A) = Σ(Xᵢ²−Dᵢ)·Iᵢ / Σ Iᵢ and Iᵢ = 1/(2(A+Dᵢ)²). X = MLEs, D = squared SEs.
function _ape_prior_var(X::Vector{Float64}, D::Vector{Float64};
                        minvar::Float64 = 1e-6, maxvar::Float64 = 400.0)
    S = X .^ 2
    Ahat(A) = begin
        I = 1.0 ./ (2.0 .* (A .+ D) .^ 2)
        sum((S .- D) .* I) / sum(I)
    end
    obj(A) = Ahat(A) - A
    obj(minvar) < 0 && return minvar
    obj(maxvar) > 0 && return maxvar
    lo, hi = minvar, maxvar               # bisection for the root of obj
    for _ in 1:200
        mid = 0.5 * (lo + hi)
        om = obj(mid)
        abs(om) < 1e-10 && return mid
        (obj(lo) * om <= 0) ? (hi = mid) : (lo = mid)
    end
    return 0.5 * (lo + hi)
end

# Shrink one gene's contrast coefficient. counts/offset are per-sample vectors;
# `coef` is the 1-based coefficient index; S is the Cauchy prior scale (nat-log).
# Returns (map_coef, sd_coef) on the natural-log scale.
function _apeglm_gene(counts::AbstractVector{<:Real}, X::Matrix{Float64},
                      offset::Vector{Float64}, α::Float64, coef::Int, S::Float64,
                      β_init::Vector{Float64}, ws::LBFGSWorkspace)
    n, p = size(X)
    r = 1.0 / α                           # NB size
    σ2 = 225.0                            # Normal(0,15²) on no-shrink coefs
    η = Vector{Float64}(undef, n)
    μ̃ = Vector{Float64}(undef, n)

    fg! = function (g, β)
        @inbounds for i in 1:n
            s = offset[i]
            for c in 1:p; s += X[i, c] * β[c]; end
            η[i] = s
            μ̃[i] = exp(min(s, 700.0))
        end
        # negative log-likelihood
        nll = 0.0
        @inbounds for i in 1:n
            nll -= counts[i] * η[i] - (counts[i] + r) * log(r + μ̃[i])
        end
        # negative log-prior
        npr = 0.0
        @inbounds for c in 1:p
            npr += c == coef ? log1p(β[c]^2 / S^2) : β[c]^2 / (2σ2)
        end
        if g !== nothing
            @inbounds for c in 1:p
                gc = 0.0
                for i in 1:n
                    gc -= X[i, c] * (counts[i] - (counts[i] + r) * μ̃[i] / (r + μ̃[i]))
                end
                gc += c == coef ? 2β[c] / (S^2 + β[c]^2) : β[c] / σ2
                g[c] = gc
            end
        end
        return nll + npr
    end

    β = copy(β_init)
    lbfgs!(fg!, β, ws; maxiter = 200, gtol = 1e-7)

    # Laplace posterior SD: H = XᵀW̃X + prior curvature; cov = H⁻¹.
    @inbounds for i in 1:n
        s = offset[i]
        for c in 1:p; s += X[i, c] * β[c]; end
        μ̃[i] = exp(min(s, 700.0))
    end
    H = zeros(p, p)
    @inbounds for i in 1:n
        w̃ = (counts[i] + r) * r * μ̃[i] / (r + μ̃[i])^2
        for c1 in 1:p
            xw = X[i, c1] * w̃
            for c2 in c1:p
                H[c1, c2] += xw * X[i, c2]
            end
        end
    end
    @inbounds for c1 in 1:p, c2 in c1+1:p
        H[c2, c1] = H[c1, c2]
    end
    @inbounds for c in 1:p
        H[c, c] += c == coef ? 2 * (S^2 - β[c]^2) / (S^2 + β[c]^2)^2 : 1.0 / σ2
    end
    L = zeros(p, p); v1 = zeros(p); v2 = zeros(p); e = zeros(p); e[coef] = 1.0
    sd_coef = if isnan(_chol_logdet!(L, H, p))
        NaN
    else
        _chol_solve!(v2, L, e, v1, p)
        sqrt(max(v2[coef], 0.0))
    end
    return β[coef], sd_coef
end

# Replace log2FC/lfcSE in `res`-style vectors with apeGLM-shrunken values.
# mle_l2fc / mle_lfcSE are the MLE (Wald) estimates used for the adaptive prior.
function _apeglm_shrink(Ksg::Matrix{Float64}, X::Matrix{Float64}, sf::Vector{Float64},
                        α::Vector{Float64}, coef::Int, keep::BitVector,
                        mle_l2fc::Vector{Float64}, mle_lfcSE::Vector{Float64})
    n_samples, n_genes = size(Ksg); p = size(X, 2)
    offset = log.(sf)
    invln2 = 1.0 / log(2.0); ln2 = log(2.0)

    # adaptive Cauchy scale from the MLE distribution (natural-log units)
    good = [j for j in 1:n_genes if keep[j] && isfinite(mle_l2fc[j]) && isfinite(mle_lfcSE[j])]
    Xmle = [ln2 * mle_l2fc[j] for j in good]
    Dmle = [(ln2 * mle_lfcSE[j])^2 for j in good]
    S = min(sqrt(_ape_prior_var(Xmle, Dmle)), 1.0)

    log2FC = fill(NaN, n_genes); lfcSE = fill(NaN, n_genes)
    glm = [DispScratch(n_samples, p) for _ in 1:maxthreadid()]
    wss = [LBFGSWorkspace(p, 6) for _ in 1:maxthreadid()]
    @threads :static for j in 1:n_genes
        keep[j] || continue
        tid = threadid()
        cj = view(Ksg, :, j)
        β_init = copy(_nb_glm_fit!(cj, X, sf, α[j], glm[tid]))   # MLE β as start
        m, s = _apeglm_gene(cj, X, offset, α[j], coef, S, β_init, wss[tid])
        log2FC[j] = m * invln2
        lfcSE[j] = s * invln2
    end
    return log2FC, lfcSE, S
end
