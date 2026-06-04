# =============================================================================
# Minimal math utilities — no StatsBase dependency
# =============================================================================

"""Geometric mean of a vector (of positive values)."""
function geomean(x::AbstractVector{<:Real})
    n = length(x)
    n == 0 && return 0.0
    exp(sum(log ∘ Float64, x) / n)
end

"""Median (allocates a sorted copy)."""
function _median(x::AbstractVector{<:Real})
    n = length(x)
    n == 0 && return 0.0
    s = sort(collect(Float64, x))
    if isodd(n)
        return s[(n + 1) ÷ 2]
    else
        h = n ÷ 2
        return (s[h] + s[h + 1]) / 2
    end
end

"""Log geometric mean, treating zeros as missing. Returns -Inf if all zero."""
function log_geomean_nonzero(x::AbstractVector{<:Real})
    s = 0.0
    n = length(x)
    n == 0 && return -Inf
    for xi in x
        if xi > 0
            s += log(Float64(xi))
        end
    end
    s / n
end

"""Column means of a matrix (samples × genes)."""
function _colmeans(X::AbstractMatrix{<:Real})
    n = size(X, 1)
    Float64[sum(view(X, :, j)) / n for j in 1:size(X, 2)]
end

"""Column variances (sample variance, n-1 denominator)."""
function _colvariances(X::AbstractMatrix{<:Real})
    n = size(X, 1)
    n <= 1 && return zeros(size(X, 2))
    means = _colmeans(X)
    Float64[sum((X[i, j] - means[j])^2 for i in 1:n) / (n - 1) for j in 1:size(X, 2)]
end

"""Row means of a matrix."""
function _rowmeans(X::AbstractMatrix{<:Real})
    m = size(X, 2)
    Float64[sum(view(X, i, :)) / m for i in 1:size(X, 1)]
end

"""Median absolute deviation (MAD)."""
function _mad(x::AbstractVector{<:Real})
    med = _median(x)
    _median(abs.(x .- med))
end
