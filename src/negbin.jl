# =============================================================================
# Negative Binomial (μ, α) parameterization — zero dependencies
#
# NB2: Var(Y) = μ + α·μ²
#   α = dispersion (DESeq2 convention)
#   ϕ = 1/α = "size" parameter
#
# Type-generic for ForwardDiff compatibility.
# =============================================================================

"""
    nb_logpmf(k, μ, α)

Log probability mass function of NB2(μ, α) at count k.
"""
@inline function nb_logpmf(k, μ, α)
    μ = max(μ, 1e-10)
    ϕ = one(α) / α
    p = ϕ / (ϕ + μ)
    _loggamma(k + ϕ) - _loggamma(k + one(k)) - _loggamma(ϕ) + ϕ * log(p) + k * log1p(-p)
end

"""
    nb_logpmf_split(k, μ, ϕ, lg_const)

Fast NB log-PMF for inner optimization loops where ϕ and k are fixed.
`lg_const = loggamma(k + ϕ) - loggamma(k + 1) - loggamma(ϕ)` is precomputed.
Only the μ-dependent terms are evaluated.
"""
@inline function nb_logpmf_split(k, μ, ϕ, lg_const)
    μ = max(μ, 1e-10)
    p = ϕ / (ϕ + μ)
    lg_const + ϕ * log(p) + k * log1p(-p)
end

"""
    precompute_lgamma_constants(counts, ϕ)

Precompute the loggamma terms that are constant during optimization
(when ϕ and counts are fixed, only μ varies).
Returns vector of constants and their sum.
"""
function precompute_lgamma_constants(counts::AbstractVector{Float64}, ϕ::Float64)
    n = length(counts)
    consts = Vector{Float64}(undef, n)
    s = 0.0
    @inbounds for i in 1:n
        c = _loggamma(counts[i] + ϕ) - _loggamma(counts[i] + 1.0) - _loggamma(ϕ)
        consts[i] = c
        s += c
    end
    return consts, s
end

# =============================================================================
# Sampling via Gamma-Poisson (no Distributions.jl)
# =============================================================================

"""
    rand_gamma(rng, shape, scale)

Gamma(shape, scale) via Marsaglia & Tsang's method.
"""
function rand_gamma(rng::AbstractRNG, shape::Float64, scale::Float64)
    if shape < 1.0
        return rand_gamma(rng, shape + 1.0, scale) * rand(rng)^(1.0 / shape)
    end
    d = shape - 1.0 / 3.0
    c = 1.0 / sqrt(9.0 * d)
    while true
        x = randn(rng)
        v = (1.0 + c * x)^3
        if v > 0.0
            u = rand(rng)
            if u < 1.0 - 0.0331 * x^4 || log(u) < 0.5 * x^2 + d * (1.0 - v + log(v))
                return d * v * scale
            end
        end
    end
end

"""
    rand_poisson(rng, λ)

Poisson(λ) via Knuth (λ < 30) or Ahrens-Dieter PA (λ ≥ 30).
"""
function rand_poisson(rng::AbstractRNG, λ::Float64)
    if λ < 30.0
        L = exp(-λ)
        k = 0
        p = 1.0
        while true
            k += 1
            p *= rand(rng)
            p < L && return k - 1
        end
    else
        c = 0.767 - 3.36 / λ
        β = π / sqrt(3.0 * λ)
        α_pa = β * λ
        k_val = log(c) - λ - log(β)
        while true
            u = rand(rng)
            x = (α_pa - log((1.0 - u) / u)) / β
            n = floor(Int, x + 0.5)
            n < 0 && continue
            v = rand(rng)
            y = α_pa - β * x
            t = 1.0 + exp(y)
            lhs = y + log(v / (t * t))
            rhs = k_val + n * log(λ) - _loggamma(Float64(n + 1))
            lhs <= rhs && return n
        end
    end
end

"""
    rand_negbin(rng, μ, α)

NB2(μ, α) via Gamma-Poisson mixture.
"""
function rand_negbin(rng::AbstractRNG, μ::Float64, α::Float64)
    μ <= 0.0 && return 0
    α <= 0.0 && return rand_poisson(rng, μ)
    shape = 1.0 / α
    scale = μ * α
    λ = rand_gamma(rng, shape, scale)
    rand_poisson(rng, max(λ, 0.0))
end
