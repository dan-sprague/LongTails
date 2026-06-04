# =============================================================================
# Input validation — fail fast with clear messages on invalid data.
# =============================================================================

using LinearAlgebra: rank

"""
    _check_counts(K; name="counts")

Validate a raw count matrix: finite, non-negative, integer-valued. Catches the
common mistake of passing normalized / log-transformed values to a count model.
"""
function _check_counts(K::AbstractMatrix{<:Real}; name::AbstractString = "counts")
    isempty(K) && error("$name is empty")
    if eltype(K) <: Integer
        @inbounds for v in K
            v < 0 && error("$name contains a negative value ($v); counts must be non-negative")
        end
        return nothing
    end
    @inbounds for v in K
        isfinite(v) || error("$name contains a non-finite value ($v); counts must be finite non-negative integers")
        v < 0 && error("$name contains a negative value ($v); counts must be non-negative")
        v == round(v) || error("$name contains a non-integer value ($v); pass raw counts, not normalized or log-transformed values")
    end
    return nothing
end

"""
    _check_design(X; require_replicates=true)

Validate a model matrix: full column rank, and (optionally) residual df > 0.
"""
function _check_design(X::AbstractMatrix{<:Real}; require_replicates::Bool = true)
    m, p = size(X)
    p == 0 && error("design has no columns (need an intercept or at least one term)")
    r = rank(X)
    r == p || error("design matrix is rank-deficient (rank $r < $p columns): collinear covariates, or a factor level with no samples?")
    if require_replicates && !(m > p)
        error("number of samples ($m) ≤ number of model coefficients ($p): no residual degrees of freedom to estimate dispersion — simplify the design or add replicates")
    end
    return nothing
end

"""Validate size factors against the sample count."""
function _check_sizefactors(sf::AbstractVector, n::Int)
    length(sf) == n || error("size factors length ($(length(sf))) ≠ number of samples ($n)")
    all(s -> isfinite(s) && s > 0, sf) || error("size factors must be finite and strictly positive")
    return nothing
end
