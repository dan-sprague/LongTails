# =============================================================================
# glmGamPoi-style fast dispersion (Ahlmann-Eltze & Huber 2020), as used by
# DESeq2's fitType="glmGamPoi". The gene-wise overdispersion MLE objective is the
# same NB + Cox-Reid profile we already optimize (so the gene-est is reused); the
# difference is the TREND (local weighted median) and the SHRINKAGE (quasi-
# likelihood + limma-style empirical Bayes), then mapped back to a DESeq2 α.
#
# Per-gene work reuses the allocation-free gene-est; the trend/shrinkage are
# O(genes) one-time (not the inner hot path).
# =============================================================================

using Optim: optimize, NelderMead, minimizer
import Distributions

# Weighted median (matrixStats weightedMedian, interpolate=FALSE): smallest value
# whose cumulative weight reaches half the total. `perm` is reused scratch.
function _weighted_median!(perm::Vector{Int}, vals::AbstractVector{Float64}, w::Vector{Float64})
    n = length(vals)
    sortperm!(view(perm, 1:n), vals)
    half = 0.5 * sum(w)
    c = 0.0
    @inbounds for k in 1:n
        i = perm[k]; c += w[i]
        c >= half && return vals[i]
    end
    return vals[perm[n]]
end

# Local weighted-median trend of y over the rank-ordering of x (glmGamPoi
# loc_median_fit; fraction=0.1, Gaussian weights over a rank window). Returns one
# fitted value per input, in the original order.
function _loc_median_fit(x::Vector{Float64}, y::Vector{Float64}; fraction::Float64=0.1)
    n = length(x)
    n <= 2 && return copy(y)
    npoints = max(1, min(round(Int, n * fraction), n))
    half = npoints ÷ 2
    half == 0 && return copy(y)
    ord = sortperm(x); ys = y[ord]
    ts = range(-3.0, 3.0, length = 2half + 1)
    w = [exp(-0.5 * t^2) for t in ts]            # dnorm (scale-invariant for the median)
    res = Vector{Float64}(undef, n)
    buf = Vector{Float64}(undef, 2half + 1)
    perm = Vector{Int}(undef, 2half + 1)
    lo, hi = half + 1, n - half

    # The windowed weighted median moves smoothly as the window slides, so evaluate it
    # on a stride and linearly interpolate — O(n/stride · window) instead of O(n · window).
    stride = max(1, half ÷ 16)
    epos = collect(lo:stride:hi)
    epos[end] == hi || push!(epos, hi)
    eval_one(idx) = (@inbounds for k in 1:(2half + 1); buf[k] = ys[idx - half - 1 + k]; end;
                     _weighted_median!(perm, buf, w))
    ev = [eval_one(idx) for idx in epos]
    @inbounds for e in 1:(length(epos) - 1)
        i0, i1, v0, v1 = epos[e], epos[e+1], ev[e], ev[e+1]
        for idx in i0:i1
            res[idx] = v0 + (v1 - v0) * (idx - i0) / (i1 - i0)
        end
    end
    res[hi] = ev[end]
    @inbounds for idx in 1:half; res[idx] = res[lo]; end
    @inbounds for idx in (hi + 1):n; res[idx] = res[hi]; end
    out = Vector{Float64}(undef, n)
    @inbounds for k in 1:n; out[ord[k]] = res[k]; end
    return out
end

# Assign each query a trend value = the fit value at the nearest fitted abundance.
function _assign_nearest(query::Vector{Float64}, xfit::Vector{Float64}, yfit::Vector{Float64})
    isempty(xfit) && return fill(NaN, length(query))
    o = sortperm(xfit); xs = xfit[o]; yo = yfit[o]; nf = length(xs)
    out = Vector{Float64}(undef, length(query))
    @inbounds for i in eachindex(query)
        k = searchsortedfirst(xs, query[i])
        nk = if k <= 1; 1
        elseif k > nf; nf
        else
            (query[i] - xs[k-1]) <= (xs[k] - query[i]) ? k - 1 : k
        end
        out[i] = yo[nk]
    end
    return out
end

# limma-style empirical-Bayes shrinkage of quasi-likelihood dispersions (Smyth 2004):
# fit (σ₀², df₀) by ML against an F(df, df₀) prior, then var_post = (df₀σ₀² + df·s²)/(df₀+df).
function _variance_prior(s2::Vector{Float64}, df::Real)
    good = Float64[x for x in s2 if isfinite(x) && x > 0]
    if length(good) < 2
        return 1.0, Inf, copy(s2)
    end
    obj(par) = -sum(Distributions.logpdf(Distributions.FDist(df, exp(par[2])), x / exp(par[1])) - par[1]
                    for x in good)
    r = optimize(obj, [0.0, 0.0], NelderMead())
    a, b = minimizer(r); variance0 = exp(a); df0 = exp(b)
    var_post = [(isfinite(x) && x > 0) ? (df0 * variance0 + df * x) / (df0 + df) : x for x in s2]
    return variance0, df0, var_post
end

# Full glmGamPoi dispersion path given the gene-wise MLE and base means.
# Returns the DESeq2-α-mapped final dispersions and the (loc-median) trend.
function _dispersions_glmgampoi(α_mle::Vector{Float64}, baseMeans::Vector{Float64},
                                m::Int, p::Int; minDisp::Float64, maxDisp::Float64)
    G = length(α_mle)
    useForFit = α_mle .> 100 * minDisp
    bm_fit = baseMeans[useForFit]; disp_fit = α_mle[useForFit]
    trend_fit = _loc_median_fit(bm_fit, disp_fit)
    disp_trend = _assign_nearest(baseMeans, bm_fit, trend_fit)

    # quasi-likelihood dispersion and EB shrinkage (scalar prior)
    ql = [(1.0 + baseMeans[g] * α_mle[g]) / (1.0 + baseMeans[g] * disp_trend[g]) for g in 1:G]
    df = max(m - p, 1)
    _, _, var_post = _variance_prior(ql, df)

    α_final = Vector{Float64}(undef, G)
    @inbounds for g in 1:G
        bm = baseMeans[g]
        dm = (var_post[g] * (bm + bm^2 * disp_trend[g]) - bm) / max(bm^2, 1e-300)
        α_final[g] = clamp(dm, minDisp, maxDisp)
    end
    return α_final, disp_trend
end
