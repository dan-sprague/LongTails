# =============================================================================
# Differential expression: a formula interface over the NB-GLM + DESeq2 dispersions
#
#   res = @deg begin
#       counts   = K                  # genes × samples (raw counts)
#       samples  = coldata            # NamedTuple or DataFrame of per-sample covariates
#       design   = ~ batch + condition
#       contrast = condition => (treated, control)   # comparison to test
#       test     = Wald               # or LRT(reduced = ~ batch)
#       genes    = gene_ids           # optional row labels
#   end
#
# Pipeline: median-of-ratios size factors → DESeq2 dispersions → per-gene
# negative-binomial GLM (log link) → Wald or likelihood-ratio test →
# Benjamini–Hochberg adjustment. Returns a `DEGResult`.
#
# The GLM reuses the allocation-free machinery in dispersion.jl: the IRLS weight
# w_i = μ_i/(1 + α μ_i) is exactly the Cox-Reid weight, so X'WX is the Fisher
# information and (X'WX)⁻¹ gives the coefficient covariance for the Wald test.
# =============================================================================

import Distributions          # FDist quantile for the Cook's-distance cutoff
using Statistics: quantile    # baseMean quantiles for independent filtering

struct DEGResult
    gene::Vector{String}
    baseMean::Vector{Float64}
    log2FoldChange::Vector{Float64}
    lfcSE::Vector{Float64}
    stat::Vector{Float64}
    pvalue::Vector{Float64}
    padj::Vector{Float64}
    dispersion::Vector{Float64}
    test::Symbol
    contrast::String
end

Base.length(r::DEGResult) = length(r.gene)

function Base.show(io::IO, r::DEGResult)
    n = length(r)
    nsig05 = count(p -> !isnan(p) && p < 0.05, r.padj)
    nsig10 = count(p -> !isnan(p) && p < 0.10, r.padj)
    @printf(io, "DEGResult: %d genes | %s test | contrast: %s\n", n, r.test, r.contrast)
    @printf(io, "  significant: %d at padj<0.05, %d at padj<0.10\n", nsig05, nsig10)
    ord = sortperm(r.padj; by = x -> isnan(x) ? Inf : x)
    k = min(10, n)
    @printf(io, "  %-16s %10s %8s %8s %10s %10s\n",
            "gene", "baseMean", "log2FC", "lfcSE", "pvalue", "padj")
    for i in 1:k
        j = ord[i]
        @printf(io, "  %-16s %10.1f %8.3f %8.3f %10.2e %10.2e\n",
                r.gene[j], r.baseMean[j], r.log2FoldChange[j], r.lfcSE[j], r.pvalue[j], r.padj[j])
    end
    n > k && @printf(io, "  … %d more genes\n", n - k)
end

# --- design matrix from a formula --------------------------------------------
# samples is a NamedTuple or DataFrame; getproperty works for both.
_col(samples, name::Symbol) = getproperty(samples, name)

# A term is a Vector{Symbol}: length 1 = main effect, length ≥2 = interaction.
# Sub-design for one variable: numeric → one column; categorical → dummy per
# non-reference level (treatment coding, reference = first level or `refs` override).
function _var_subdesign(samples, v::Symbol, n::Int, refs::Dict{Symbol,String})
    x = collect(_col(samples, v))
    if eltype(x) <: Number
        return Vector{Float64}[Float64.(x)], String[string(v)]
    end
    sv = string.(x)
    levels = sort(unique(sv))
    ref = get(refs, v, first(levels))
    ref in levels || error("contrast reference \"$ref\" not a level of $v (levels: $levels)")
    cols = Vector{Float64}[]; names = String[]
    for lev in levels
        lev == ref && continue
        push!(cols, Float64.(sv .== lev))
        push!(names, string(v) * ": " * lev)
    end
    return cols, names
end

# Columns for one (possibly interaction) term = row-wise products over the
# Cartesian product of its variables' sub-designs.
function _term_columns(samples, term::Vector{Symbol}, n::Int, refs::Dict{Symbol,String})
    cols = Vector{Float64}[ones(n)]; names = String[""]
    for v in term
        vc, vn = _var_subdesign(samples, v, n, refs)
        newc = Vector{Float64}[]; newn = String[]
        for (c, cn) in zip(cols, names), (d, dn) in zip(vc, vn)
            push!(newc, c .* d)
            push!(newn, isempty(cn) ? dn : cn * " & " * dn)
        end
        cols = newc; names = newn
    end
    return cols, names
end

function _design_matrix(samples, terms::Vector{Vector{Symbol}}, intercept::Bool, n::Int;
                        refs::Dict{Symbol,String} = Dict{Symbol,String}())
    cols = Vector{Vector{Float64}}()
    names = String[]
    if intercept
        push!(cols, ones(n)); push!(names, "(Intercept)")
    end
    for term in terms
        tc, tn = _term_columns(samples, term, n, refs)
        append!(cols, tc); append!(names, tn)
    end
    isempty(cols) && error("design has no columns (need an intercept or at least one term)")
    return Matrix(reduce(hcat, cols)), names
end

# Normalize a user-supplied design (Vector of Symbol and/or Vector{Symbol}) to terms.
_normterms(design::AbstractVector) =
    Vector{Symbol}[t isa Symbol ? Symbol[t] : collect(Symbol, t) for t in design]

# --- NB GLM (log link) via IRLS; leaves s.L = chol(X'WX) at the converged μ ---
function _nb_glm_fit!(counts::AbstractVector{<:Real}, X::Matrix{Float64},
                      sf::Vector{Float64}, α::Float64, s::DispScratch;
                      maxiter::Int = 100, tol::Float64 = 1e-8)
    n = length(counts); p = size(X, 2); minmu = 0.5
    μ = s.mu_hat; w = s.w; z = s.z; A = s.A; rhs = s.rhs; β = s.beta

    fill!(β, 0.0); acc = 0.0
    @inbounds for i in 1:n
        acc += max(counts[i] / sf[i], minmu)
    end
    β[1] = log(acc / n)
    @inbounds for i in 1:n
        xb = 0.0
        for j in 1:p
            xb += X[i, j] * β[j]
        end
        μ[i] = max(exp(xb), minmu)
    end

    for _ in 1:maxiter
        @inbounds for i in 1:n
            ms = μ[i] * sf[i]
            w[i] = ms / (1.0 + α * ms)
            z[i] = log(μ[i]) + (counts[i] - ms) / ms
        end
        @inbounds for c in eachindex(A); A[c] = 0.0; end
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
        isnan(_chol_logdet!(s.L, A, p)) && break
        _chol_solve!(s.v2, s.L, rhs, s.v1, p)
        maxd = 0.0
        ok = true
        @inbounds for j in 1:p
            isfinite(s.v2[j]) || (ok = false)
            maxd = max(maxd, abs(s.v2[j] - β[j]))
            β[j] = s.v2[j]
        end
        ok || break
        @inbounds for i in 1:n
            xb = 0.0
            for j in 1:p
                xb += X[i, j] * β[j]
            end
            μ[i] = max(exp(xb), minmu)
        end
        maxd < tol && break
    end

    _glm_covariance!(s, X, sf, α, n, p)
    return β
end

# Build X'WX at the fitted means s.mu_hat (weights at dispersion α) into s.A and
# factor into s.L for the Wald covariance.
function _glm_covariance!(s::DispScratch, X::Matrix{Float64}, sf::Vector{Float64},
                          α::Float64, n::Int, p::Int)
    A = s.A
    @inbounds for c in eachindex(A); A[c] = 0.0; end
    @inbounds for i in 1:n
        ms = s.mu_hat[i] * sf[i]
        wi = ms / (1.0 + α * ms)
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
    _chol_logdet!(s.L, A, p)
    return nothing
end

# NB log-likelihood at the GLM fit (used by the LRT).
function _nb_glm_loglik!(counts::AbstractVector{<:Real}, X::Matrix{Float64},
                         sf::Vector{Float64}, α::Float64, s::DispScratch)
    β = _nb_glm_fit!(counts, X, sf, α, s)
    n = length(counts); p = size(X, 2)
    ll = 0.0
    @inbounds for i in 1:n
        xb = 0.0
        for j in 1:p
            xb += X[i, j] * β[j]
        end
        ll += nb_logpmf(counts[i], max(exp(xb) * sf[i], 1e-10), α)
    end
    return ll
end

# --- per-gene Wald and LRT ----------------------------------------------------
function _wald_all(Ksg::Matrix{Float64}, X::Matrix{Float64}, sf::Vector{Float64},
                   α::Vector{Float64}, coef_idx::Int, keep::BitVector, elig::BitVector,
                   cooksdisp::Vector{Float64})
    n_samples, n_genes = size(Ksg); p = size(X, 2)
    log2FC = fill(NaN, n_genes); lfcSE = fill(NaN, n_genes)
    stat = fill(NaN, n_genes); pval = fill(NaN, n_genes)
    maxc = fill(-1.0, n_genes); argc = zeros(Int, n_genes)
    scratch = [DispScratch(n_samples, p) for _ in 1:maxthreadid()]
    invln2 = 1.0 / log(2.0)
    @threads :static for j in 1:n_genes
        keep[j] || continue
        s = scratch[threadid()]
        cj = view(Ksg, :, j)
        β = _nb_glm_fit!(cj, X, sf, α[j], s)
        # SE of coef: diagonal of (X'WX)⁻¹ via solving e_k
        fill!(s.rhs, 0.0); s.rhs[coef_idx] = 1.0
        _chol_solve!(s.v2, s.L, s.rhs, s.v1, p)
        seβ = sqrt(max(s.v2[coef_idx], 0.0))
        b = β[coef_idx]
        log2FC[j] = b * invln2
        lfcSE[j] = seβ * invln2
        z = seβ > 0.0 ? b / seβ : 0.0
        stat[j] = z
        pval[j] = _normal_2sided_p(z)
        maxc[j], argc[j] = _gene_maxcooks(cj, X, sf, α[j], cooksdisp[j], s, elig, p)
    end
    return log2FC, lfcSE, stat, pval, maxc, argc
end

function _lrt_all(Ksg::Matrix{Float64}, X::Matrix{Float64}, Xr::Matrix{Float64},
                  sf::Vector{Float64}, α::Vector{Float64}, coef_idx::Int,
                  keep::BitVector, elig::BitVector, cooksdisp::Vector{Float64})
    n_samples, n_genes = size(Ksg); p = size(X, 2); pr = size(Xr, 2)
    df = p - pr
    df > 0 || error("LRT reduced model must have fewer parameters than the full model")
    log2FC = fill(NaN, n_genes); lfcSE = fill(NaN, n_genes)
    stat = fill(NaN, n_genes); pval = fill(NaN, n_genes)
    maxc = fill(-1.0, n_genes); argc = zeros(Int, n_genes)
    sc_full = [DispScratch(n_samples, p) for _ in 1:maxthreadid()]
    sc_red = [DispScratch(n_samples, pr) for _ in 1:maxthreadid()]
    invln2 = 1.0 / log(2.0)
    @threads :static for j in 1:n_genes
        keep[j] || continue
        tid = threadid()
        cj = view(Ksg, :, j)
        llf = _nb_glm_loglik!(cj, X, sf, α[j], sc_full[tid])   # leaves the full-model fit in sc_full
        coef_idx > 0 && (log2FC[j] = sc_full[tid].beta[coef_idx] * invln2)
        maxc[j], argc[j] = _gene_maxcooks(cj, X, sf, α[j], cooksdisp[j], sc_full[tid], elig, p)
        llr = _nb_glm_loglik!(cj, Xr, sf, α[j], sc_red[tid])
        lr = max(2.0 * (llf - llr), 0.0)
        stat[j] = lr
        pval[j] = _chisq_ccdf(lr, df)
    end
    return log2FC, lfcSE, stat, pval, maxc, argc
end

# Benjamini–Hochberg, skipping NaN p-values.
function _bh(p::Vector{Float64})
    n = length(p); padj = fill(NaN, n)
    idx = [i for i in 1:n if !isnan(p[i])]
    m = length(idx); m == 0 && return padj
    ord = sort(idx; by = i -> p[i])
    prev = 1.0
    for rank in m:-1:1
        i = ord[rank]
        prev = min(prev, p[i] * m / rank)
        padj[i] = prev
    end
    return padj
end

"""
    deg(counts, samples; design, intercept=true, contrast=nothing,
        test=:Wald, reduced=nothing, genes=nothing, min_count=1)

Functional entry point behind `@deg`. `counts` is genes × samples; `samples` is a
NamedTuple or DataFrame; `design` is a `Vector{Symbol}` of covariate columns;
`contrast` is `(factor, num, den)` or `nothing`. See `@deg` for the macro form.
"""
function deg(counts::AbstractMatrix{<:Real}, samples;
             design::AbstractVector, intercept::Bool = true,
             contrast = nothing, test::Symbol = :Wald,
             reduced::Union{Nothing,AbstractVector} = nothing,
             genes::Union{Nothing,AbstractVector} = nothing,
             min_count::Real = 0, alpha::Real = 0.1,
             cooks::Bool = true, independent::Bool = true, shrink::Bool = false,
             replace::Bool = true, min_replicates_for_replace::Int = 7,
             fitType::Symbol = :parametric)
    n_genes, n_samples = size(counts)
    _check_counts(counts)
    terms = _normterms(design)

    # Validate that design / reduced / contrast reference columns of `samples` that
    # exist and have the right length, before any fitting.
    rterms = reduced === nothing ? Vector{Symbol}[] : _normterms(reduced)
    for v in unique(reduce(vcat, vcat(terms, rterms); init = Symbol[]))
        hasproperty(samples, v) || error("design variable `$v` is not a column of `samples`")
        nv = length(collect(_col(samples, v)))
        nv == n_samples || error("`samples.$v` has length $nv ≠ number of samples ($n_samples)")
    end
    if contrast !== nothing
        hasproperty(samples, contrast.factor) ||
            error("contrast factor `$(contrast.factor)` is not a column of `samples`")
        levs = unique(string.(collect(_col(samples, contrast.factor))))
        contrast.num == contrast.den &&
            error("contrast levels must differ (got `$(contrast.num)` for both)")
        contrast.num in levs ||
            error("contrast level `$(contrast.num)` is not a level of `$(contrast.factor)` (levels: $levs)")
        contrast.den in levs ||
            error("contrast level `$(contrast.den)` is not a level of `$(contrast.factor)` (levels: $levs)")
    end

    Ksg = permutedims(Matrix{Float64}(counts))   # samples × genes (engine layout)

    refs = Dict{Symbol,String}()
    contrast_str = "(none)"
    if contrast !== nothing
        refs[contrast.factor] = contrast.den
        contrast_str = string(contrast.factor) * ": " * contrast.num * " vs " * contrast.den
    end

    X, coefnames = _design_matrix(samples, terms, intercept, n_samples; refs = refs)
    sf = estimate_size_factors(Ksg)
    disp = estimate_dispersions(Ksg, X, sf; fitType = fitType)
    α = disp.α_final
    baseMeans = disp.baseMeans

    gnames = genes === nothing ? ["gene$i" for i in 1:n_genes] : String.(string.(collect(genes)))
    length(gnames) == n_genes || error("`genes` length ($(length(gnames))) ≠ number of genes ($n_genes)")
    # Test every non-all-zero gene (like DESeq2); `min_count` is an optional extra filter.
    keep = BitVector((baseMeans .> 0) .& (baseMeans .>= min_count))
    elig = _eligible_for_cooks(X)
    cooksdisp = cooks ? _robust_mom_disp(Ksg, X, sf) : α   # robust MoM disp for Cook's

    if test === :Wald
        coef_idx = if contrast === nothing
            intercept ? 2 : 1
        else
            target = string(contrast.factor) * ": " * contrast.num
            ci = findfirst(==(target), coefnames)
            ci === nothing && error("contrast coefficient \"$target\" not found; coefficients: $coefnames")
            ci
        end
        log2FC, lfcSE, stat, pval, maxc, argc = _wald_all(Ksg, X, sf, α, coef_idx, keep, elig, cooksdisp)
    elseif test === :LRT
        reduced === nothing && error("LRT requires `test = LRT(reduced = ~ ...)`")
        Xr, _ = _design_matrix(samples, _normterms(reduced), intercept, n_samples; refs = refs)
        coef_idx = if contrast === nothing
            0
        else
            ci = findfirst(==(string(contrast.factor) * ": " * contrast.num), coefnames)
            ci === nothing ? 0 : ci
        end
        log2FC, lfcSE, stat, pval, maxc, argc = _lrt_all(Ksg, X, Xr, sf, α, coef_idx, keep, elig, cooksdisp)
    else
        error("unknown test $test (use Wald or LRT)")
    end

    # apeGLM LFC shrinkage: replace MLE log2FC/lfcSE with the shrunken posterior
    # (test statistics and p-values are kept, as in DESeq2 lfcShrink).
    if shrink
        coef_idx > 0 || error("shrink=true requires a `contrast` (the coefficient to shrink)")
        log2FC, lfcSE, _ = _apeglm_shrink(Ksg, X, sf, α, coef_idx, keep, log2FC, lfcSE)
    end

    # Cook's-distance outlier filtering: pvalue → NA above the F(p, m-p) cutoff.
    m, p = n_samples, size(X, 2)
    if cooks && m > p && any(elig)
        cutoff = Distributions.quantile(Distributions.FDist(p, m - p), 0.99)
        # DESeq2 default: replace outlier counts (cells with ≥ minrep reps) and refit,
        # rather than NA-ing the gene. Genes whose outliers can't be replaced fall
        # through to the Cook's-NA path below.
        if replace && test === :Wald
            _replace_outliers!(log2FC, lfcSE, stat, pval, maxc, baseMeans, α,
                               Ksg, X, sf, disp.a0, disp.a1, disp.σ²_prior, cooksdisp,
                               coef_idx, cutoff, min_replicates_for_replace, keep)
        end
        # 2-level single-factor heuristic: exempt a flagged gene if ≥3 counts exceed
        # the flagged sample's count (the outlier is not an extreme low value).
        twolevel = length(terms) == 1 && length(terms[1]) == 1 &&
                   !(eltype(collect(_col(samples, terms[1][1]))) <: Number) &&
                   length(unique(string.(collect(_col(samples, terms[1][1]))))) == 2
        for j in 1:n_genes
            (isnan(pval[j]) || maxc[j] <= cutoff) && continue
            if twolevel && argc[j] > 0
                cj = view(Ksg, :, j)
                count(>(cj[argc[j]]), cj) >= 3 && continue
            end
            pval[j] = NaN
        end
    end

    padj = independent ? _independent_filter(pval, baseMeans; alpha = Float64(alpha)) : _bh(pval)
    return DEGResult(gnames, baseMeans, log2FC, lfcSE, stat, pval, padj, α, test, contrast_str)
end

# --- variance-stabilizing transformation (P4) --------------------------------
"""
    vst(counts; blind=true, samples=nothing, design=nothing)

DESeq2 parametric variance-stabilizing transformation. Returns a genes × samples
matrix on a log2-like, approximately homoskedastic scale (for PCA/clustering/QA).
With `blind=true` (default) the dispersion trend is fit with an intercept-only
design; otherwise pass `samples` and `design` to use a design-aware trend.

Closed form (DESeq2 `getVarianceStabilizedData`, parametric branch), for a
size-factor-normalized count q and trend α(μ)=a0+a1/μ:
    vst(q) = log2( (1 + a1 + 2 a0 q + 2√(a0 q (1 + a1 + a0 q))) / (4 a0) ).
"""
function vst(counts::AbstractMatrix{<:Real};
             blind::Bool = true, samples = nothing, design = nothing)
    _check_counts(counts)
    n_genes, n_samples = size(counts)
    Ksg = permutedims(Matrix{Float64}(counts))
    sf = estimate_size_factors(Ksg)
    X = (blind || samples === nothing || design === nothing) ?
        ones(n_samples, 1) :
        first(_design_matrix(samples, _normterms(design), true, n_samples))
    disp = estimate_dispersions(Ksg, X, sf)
    a0, a1 = disp.a0, disp.a1
    a0 > 0 || error("VST requires a positive asymptotic dispersion (a0); parametric fit failed")
    inv4a0 = 1.0 / (4a0); ln2 = log(2.0)
    out = Matrix{Float64}(undef, n_genes, n_samples)
    @inbounds for j in 1:n_samples, g in 1:n_genes
        q = counts[g, j] / sf[j]
        out[g, j] = log((1 + a1 + 2a0 * q + 2 * sqrt(a0 * q * (1 + a1 + a0 * q))) * inv4a0) / ln2
    end
    return out
end

# --- independent filtering + Cook's distance (P2) ----------------------------
# Cleveland LOWESS (tricube kernel, local linear, no robustness iterations —
# adequate for the smooth numRej(θ) curve DESeq2 smooths with f=1/5).
function _lowess(x::Vector{Float64}, y::Vector{Float64}, f::Float64)
    n = length(x)
    r = max(2, Int(ceil(f * n)))
    yhat = similar(y)
    for i in 1:n
        d = abs.(x .- x[i])
        h = sort(d)[min(r, n)]
        h = h <= 0 ? maximum(d) + eps() : h
        w = @. (1 - clamp(d / h, 0, 1)^3)^3
        sw = sum(w); swx = sum(w .* x); swy = sum(w .* y)
        swxx = sum(w .* x .* x); swxy = sum(w .* x .* y)
        denom = sw * swxx - swx^2
        if abs(denom) < 1e-12
            yhat[i] = swy / sw
        else
            b = (sw * swxy - swx * swy) / denom
            a = (swy - b * swx) / sw
            yhat[i] = a + b * x[i]
        end
    end
    return yhat
end

# DESeq2 independent filtering: sweep baseMean quantiles, maximize rejections at
# `alpha`, pick the threshold one RMSE below the smoothed peak (results.R:669).
function _independent_filter(pval::Vector{Float64}, filt::Vector{Float64}; alpha::Float64 = 0.1)
    n = length(pval)
    padj = fill(NaN, n)
    valid = findall(i -> !isnan(pval[i]), 1:n)
    isempty(valid) && return padj
    fv = filt[valid]; pv = pval[valid]
    lowerQ = count(==(0.0), fv) / length(fv)
    upperQ = lowerQ < 0.95 ? 0.95 : 1.0
    theta = collect(range(lowerQ, upperQ, length = 50))
    cutoffs = [quantile(fv, t) for t in theta]
    numRej = zeros(Int, 50)
    filtcols = [fill(NaN, length(pv)) for _ in 1:50]
    for (k, c) in enumerate(cutoffs)
        use = findall(>=(c), fv)
        isempty(use) && continue
        adj = _bh(pv[use])
        for (u, a) in zip(use, adj); filtcols[k][u] = a; end
        numRej[k] = count(a -> !isnan(a) && a < alpha, filtcols[k])
    end
    j = 1
    if maximum(numRej) > 10
        lo = _lowess(theta, Float64.(numRej), 0.2)
        maxFit = maximum(lo)
        resid = [numRej[i] - lo[i] for i in 1:50 if numRej[i] > 0]
        rmse = isempty(resid) ? 0.0 : sqrt(sum(resid .^ 2) / length(resid))
        thresh = maxFit - rmse
        j = something(findfirst(>(thresh), numRej),
              something(findfirst(>(0.9 * maxFit), numRej),
                something(findfirst(>(0.8 * maxFit), numRej), 1)))
    end
    for (u, a) in zip(valid, filtcols[j]); padj[u] = a; end
    return padj
end

# R-style trimmed mean: drop floor(trim·n) values from each end.
function _trimmed_mean(v::AbstractVector{Float64}, trim::Float64)
    n = length(v)
    k = floor(Int, trim * n)
    s = sort(v)
    lo, hi = k + 1, n - k
    hi < lo && return sum(s) / n
    return sum(@view s[lo:hi]) / (hi - lo + 1)
end

# Robust method-of-moments dispersion for Cook's distance (DESeq2 core.R:2297).
# Uses a trimmed within-cell variance so an outlier does not inflate the dispersion
# of its own gene (which would otherwise mask it). Returns one value per gene.
function _robust_mom_disp(Ksg::Matrix{Float64}, X::Matrix{Float64}, sf::Vector{Float64})
    n_samples, n_genes = size(Ksg)
    Knorm = Ksg ./ sf                                   # normalized counts (samples × genes)
    rowkey = [X[i, :] for i in 1:n_samples]
    uniq = unique(rowkey)
    cellid = [findfirst(==(rowkey[i]), uniq) for i in 1:n_samples]
    cellsizes = [count(==(c), cellid) for c in 1:length(uniq)]
    bins(nc) = nc <= 3 ? 1 : (nc <= 23 ? 2 : 3)
    trimr = (1 / 3, 1 / 4, 1 / 8); scalec = (2.04, 1.86, 1.51)

    v = zeros(n_genes)
    validcells = [c for c in 1:length(uniq) if cellsizes[c] >= 3]
    if !isempty(validcells)
        for c in validcells
            idx = findall(==(c), cellid)
            b = bins(length(idx)); tr = trimr[b]; sc = scalec[b]
            for g in 1:n_genes
                cm = _trimmed_mean(Float64[Knorm[i, g] for i in idx], tr)
                ve = sc * _trimmed_mean(Float64[(Knorm[i, g] - cm)^2 for i in idx], tr)
                v[g] = max(v[g], ve)
            end
        end
    else
        for g in 1:n_genes
            x = Float64[Knorm[i, g] for i in 1:n_samples]
            rm = _trimmed_mean(x, 1 / 8)
            v[g] = 1.51 * _trimmed_mean(Float64[(xi - rm)^2 for xi in x], 1 / 8)
        end
    end
    α = Vector{Float64}(undef, n_genes)
    @inbounds for g in 1:n_genes
        m = sum(@view Knorm[:, g]) / n_samples
        α[g] = max((v[g] - m) / max(m^2, 1e-10), 0.04)   # minDisp 0.04 (DESeq2)
    end
    return α
end

# Samples sharing a design row with ≥ n others (DESeq2 nOrMoreInCell, n=3): only
# these contribute to maxCooks.
function _eligible_for_cooks(X::Matrix{Float64}; n::Int = 3)
    m = size(X, 1)
    elig = falses(m)
    counts = Dict{Vector{Float64},Int}()
    rows = [X[i, :] for i in 1:m]
    for r in rows; counts[r] = get(counts, r, 0) + 1; end
    for i in 1:m; elig[i] = counts[rows[i]] >= n; end
    return elig
end

# Max Cook's distance for a fitted gene (s.mu_hat = converged μ̂, s.L = chol(X'WX)
# at the FITTED dispersion). Leverage H uses the fitted-dispersion weights (matching
# s.L); the variance V uses the robust MoM dispersion so an outlier-inflated gene
# dispersion can't mask its own outlier. Returns (maxcooks, argmax). DESeq2 core.R:2353.
function _gene_maxcooks(counts::AbstractVector{<:Real}, X::Matrix{Float64},
                        sf::Vector{Float64}, α_fit::Float64, α_rob::Float64,
                        s::DispScratch, elig::BitVector, p::Int)
    n = length(counts)
    maxc = -1.0; argmax = 0
    @inbounds for i in 1:n
        elig[i] || continue
        μf = max(s.mu_hat[i] * sf[i], 1e-10)
        wi = μf / (1.0 + α_fit * μf)             # weight consistent with s.L
        # leverage H_i = w_i · xᵢᵀ (X'WX)⁻¹ xᵢ
        for c in 1:p; s.rhs[c] = X[i, c]; end
        _chol_solve!(s.v2, s.L, s.rhs, s.v1, p)
        q = 0.0
        for c in 1:p; q += X[i, c] * s.v2[c]; end
        H = clamp(wi * q, 0.0, 1.0 - 1e-8)
        V = μf + α_rob * μf^2                     # robust dispersion for the variance
        pearson2 = (counts[i] - μf)^2 / V
        ck = pearson2 / p * H / (1 - H)^2
        if ck > maxc; maxc = ck; argmax = i; end
    end
    return maxc, argmax
end

# --- outlier replacement (DESeq2 replaceOutliers + refit) --------------------
# Per-sample replicate count (samples sharing a design row).
function _cell_sizes(X::Matrix{Float64})
    m = size(X, 1)
    rows = [X[i, :] for i in 1:m]
    cnt = Dict{Vector{Float64},Int}()
    for r in rows; cnt[r] = get(cnt, r, 0) + 1; end
    return [cnt[rows[i]] for i in 1:m]
end

# For samples in cells with ≥ minrep replicates, replace counts whose Cook's
# distance exceeds the cutoff with `floor(trimmedMean_normalized × sf)` (trim 0.2),
# then refit dispersion + Wald for those genes keeping the global trend/prior.
# Mutates the per-gene result vectors and `α`/`baseMeans`/`maxc`; returns `replaced`.
function _replace_outliers!(log2FC::Vector{Float64}, lfcSE::Vector{Float64},
                            stat::Vector{Float64}, pval::Vector{Float64},
                            maxc::Vector{Float64}, baseMeans::Vector{Float64}, α::Vector{Float64},
                            Ksg::Matrix{Float64}, X::Matrix{Float64}, sf::Vector{Float64},
                            a0::Float64, a1::Float64, σ²_prior::Float64,
                            cooksdisp::Vector{Float64}, coef_idx::Int,
                            cutoff::Float64, minrep::Int, keep::BitVector)
    n_samples, n_genes = size(Ksg); p = size(X, 2)
    replaced = falses(n_genes)
    replaceable = _cell_sizes(X) .>= minrep
    any(replaceable) || return replaced
    cand = [j for j in 1:n_genes if keep[j] && maxc[j] > cutoff]
    isempty(cand) && return replaced
    minDisp = 1e-8; maxDisp = max(10.0, Float64(n_samples)); invln2 = 1.0 / log(2.0)
    scratch = [DispScratch(n_samples, p) for _ in 1:maxthreadid()]
    cimps = [Vector{Float64}(undef, n_samples) for _ in 1:maxthreadid()]
    norms = [Vector{Float64}(undef, n_samples) for _ in 1:maxthreadid()]
    @threads :static for j in cand
        tid = threadid(); s = scratch[tid]; cimp = cimps[tid]; nrm = norms[tid]
        cj = view(Ksg, :, j)
        _nb_glm_fit!(cj, X, sf, α[j], s)                  # μ̂ + s.L at fitted disp (for cooks)
        @inbounds for i in 1:n_samples; nrm[i] = cj[i] / sf[i]; end
        tb = _trimmed_mean(nrm, 0.2)
        anyrep = false
        @inbounds for i in 1:n_samples
            cimp[i] = cj[i]
            μf = max(s.mu_hat[i] * sf[i], 1e-10); wi = μf / (1.0 + α[j] * μf)
            for c in 1:p; s.rhs[c] = X[i, c]; end
            _chol_solve!(s.v2, s.L, s.rhs, s.v1, p)
            q = 0.0; for c in 1:p; q += X[i, c] * s.v2[c]; end
            H = clamp(wi * q, 0.0, 1.0 - 1e-8)
            V = μf + cooksdisp[j] * μf^2
            ck = ((cj[i] - μf)^2 / V) / p * H / (1 - H)^2
            if replaceable[i] && ck > cutoff
                cimp[i] = floor(tb * sf[i]); anyrep = true   # DESeq2 as.integer(trimMean·sf)
            end
        end
        anyrep || continue
        replaced[j] = true
        # refit dispersion (keep global trend a0/a1 and prior variance) + Wald
        bm = 0.0; @inbounds for i in 1:n_samples; bm += cimp[i] / sf[i]; end; bm /= n_samples
        _fit_mu!(cimp, X, sf, α[j], s)
        αm, lp0, lp1 = fit_dispersion_gene(cimp, X, sf, α[j], s; usePrior=false)
        lp1 < lp0 + abs(lp0) / 1e6 && (αm = α[j])
        αm = clamp(αm, minDisp, maxDisp)
        α_tr = dispersion_trend(bm, a0, a1)
        dispInit = αm > 0.1 * α_tr ? αm : α_tr
        _fit_mu!(cimp, X, sf, αm, s)
        αnew, _, _ = fit_dispersion_gene(cimp, X, sf, dispInit, s;
                                         usePrior=true, log_α_prior_mean=log(α_tr),
                                         log_α_prior_sigmasq=σ²_prior)
        αnew = clamp(αnew, minDisp, maxDisp)
        β = _nb_glm_fit!(cimp, X, sf, αnew, s)
        fill!(s.rhs, 0.0); s.rhs[coef_idx] = 1.0; _chol_solve!(s.v2, s.L, s.rhs, s.v1, p)
        seβ = sqrt(max(s.v2[coef_idx], 0.0)); b = β[coef_idx]
        log2FC[j] = b * invln2; lfcSE[j] = seβ * invln2
        z = seβ > 0.0 ? b / seβ : 0.0; stat[j] = z; pval[j] = _normal_2sided_p(z)
        baseMeans[j] = bm; α[j] = αnew; maxc[j] = 0.0      # cleared → not NA'd downstream
    end
    return replaced
end

# --- @deg macro ---------------------------------------------------------------
# Collect the symbols in a formula RHS, unwrapping `~` regardless of how it binds
# (`~ a + b` may parse as `(~a) + b`); literal 0 / -1 are intercept markers, not terms.
# Collect the variables joined by `:` (or `*`) in an interaction sub-expression.
function _interaction_vars(e)
    vs = Symbol[]
    function w(x)
        if x isa Symbol
            push!(vs, x)
        elseif x isa Expr && x.head === :call && (x.args[1] === :(:) || x.args[1] === :*)
            for a in @view x.args[2:end]; w(a); end
        elseif x isa Expr && x.head === :call && x.args[1] === :~
            w(x.args[2])   # unwrap `~` that bound to the first operand
        end
    end
    w(e)
    return vs
end

# All non-empty subsets of `vars`, ordered by increasing size (factorial expansion
# of `a*b*…`: main effects, then pairwise interactions, etc.).
function _subsets_by_size(vars::Vector{Symbol})
    n = length(vars); out = Vector{Symbol}[]
    for sz in 1:n
        idx = collect(1:sz)
        while true
            push!(out, vars[idx])
            i = sz
            while i >= 1 && idx[i] == n - sz + i; i -= 1; end
            i == 0 && break
            idx[i] += 1
            for j in i+1:sz; idx[j] = idx[j-1] + 1; end
        end
    end
    return out
end

# Parse a formula RHS into terms (each a Vector{Symbol}); `~` is unwrapped, `+`
# splits terms, `a:b` is an interaction, `a*b` expands to the full factorial,
# and `0` / `-1` / `a - 1` drop the intercept (handled separately).
function _formula_terms(ex)
    terms = Vector{Symbol}[]
    function walk(e)
        if e isa Symbol
            (e === :+ || e === :~) || push!(terms, Symbol[e])
        elseif e isa Expr && e.head === :call
            op = e.args[1]
            if op === :+
                for a in @view e.args[2:end]; walk(a); end
            elseif op === :~
                walk(e.args[2])
            elseif op === :- && length(e.args) == 3
                walk(e.args[2])                       # `a - 1`: keep left
            elseif op === :(:)
                push!(terms, _interaction_vars(e))    # interaction
            elseif op === :*
                for s in _subsets_by_size(_interaction_vars(e)); push!(terms, s); end
            end
        end
    end
    walk(ex)
    return unique(terms)
end

function _formula_has_intercept(ex)
    drop = false
    function walk(e)
        if e isa Integer
            e == 0 && (drop = true)
        elseif e isa Expr && e.head === :call && e.args[1] === :+
            for a in @view e.args[2:end]; walk(a); end
        elseif e isa Expr && e.head === :call && e.args[1] === :~
            walk(e.args[2])
        elseif e isa Expr && e.head === :call && e.args[1] === :-
            if length(e.args) == 2 && e.args[2] == 1
                drop = true                       # unary `-1`
            elseif length(e.args) == 3
                walk(e.args[2])                   # recurse left of `a - b`
                e.args[3] == 1 && (drop = true)   # `… - 1`
            end
        end
    end
    walk(ex)
    return !drop
end

_level_str(x) = x isa String ? x : (x isa Symbol ? String(x) : string(x))

function _parse_contrast(ex)
    if ex isa Expr && ex.head === :call && ex.args[1] === :(=>) &&
       ex.args[3] isa Expr && ex.args[3].head === :tuple && length(ex.args[3].args) == 2
        return ex.args[2], _level_str(ex.args[3].args[1]), _level_str(ex.args[3].args[2])
    end
    error("@deg: contrast must be `factor => (num, den)`")
end

const _DEG_KEYS = (:counts, :samples, :design, :contrast, :test, :genes,
                   :min_count, :shrink, :alpha, :cooks, :independent,
                   :replace, :min_replicates_for_replace, :fitType)

"""
    @deg begin
        counts      = K                          # genes × samples (raw counts)
        samples     = coldata                    # NamedTuple or DataFrame
        design      = ~ batch + condition        # `*`/`:` interactions allowed
        contrast    = condition => (treated, control)
        test        = Wald                       # or LRT(reduced = ~ batch)
        shrink      = true                        # apeGLM LFC shrinkage (optional)
        genes       = gene_ids                    # optional row labels
        min_count   = 1                           # baseMean filter
        alpha       = 0.1                         # independent-filtering target FDR
        cooks       = true                        # Cook's-distance outlier filtering
        independent = true                        # independent filtering of padj
    end

Streamlined differential-expression analysis on raw RNA-seq counts. Expands to a
call to [`deg`](@ref); only `counts`, `samples`, and `design` are required.
"""
macro deg(block)
    (block isa Expr && block.head === :block) || error("@deg expects a begin … end block")
    kw = Dict{Symbol,Any}()
    for stmt in block.args
        stmt isa LineNumberNode && continue
        (stmt isa Expr && stmt.head === :(=)) || error("@deg: each line must be `key = value` (got `$stmt`)")
        k = stmt.args[1]
        k in _DEG_KEYS || error("@deg: unknown key `$k`; allowed keys are $_DEG_KEYS")
        kw[k] = stmt.args[2]
    end
    for req in (:counts, :samples, :design)
        haskey(kw, req) || error("@deg requires `$req = ...`")
    end

    _terms_vec(ts) = Expr(:vect, [Expr(:vect, [QuoteNode(s) for s in t]...) for t in ts]...)
    terms = _formula_terms(kw[:design])
    intercept_flag = _formula_has_intercept(kw[:design])
    terms_expr = _terms_vec(terms)

    contrast_expr = :nothing
    if haskey(kw, :contrast)
        f, num, den = _parse_contrast(kw[:contrast])
        contrast_expr = :((factor = $(QuoteNode(f)), num = $num, den = $den))
    end

    test_sym = :Wald
    reduced_expr = :nothing
    if haskey(kw, :test)
        t = kw[:test]
        if t isa Symbol
            test_sym = t
        elseif t isa Expr && t.head === :call && t.args[1] === :LRT
            test_sym = :LRT
            for a in @view t.args[2:end]
                if a isa Expr && a.head === :kw && a.args[1] === :reduced
                    reduced_expr = _terms_vec(_formula_terms(a.args[2]))
                end
            end
        else
            error("@deg: test must be `Wald` or `LRT(reduced = ~ ...)`")
        end
    end

    opt(k, default) = haskey(kw, k) ? esc(kw[k]) : default
    genes_expr = opt(:genes, :nothing)
    mincount_expr = opt(:min_count, 0)
    shrink_expr = opt(:shrink, false)
    alpha_expr = opt(:alpha, 0.1)
    cooks_expr = opt(:cooks, true)
    indep_expr = opt(:independent, true)
    replace_expr = opt(:replace, true)
    minrep_expr = opt(:min_replicates_for_replace, 7)
    fittype_expr = if haskey(kw, :fitType)
        v = kw[:fitType]
        v isa Symbol ? QuoteNode(v) : (v isa QuoteNode ? v : esc(v))
    else
        QuoteNode(:parametric)
    end

    return quote
        deg($(esc(kw[:counts])), $(esc(kw[:samples]));
            design = $terms_expr, intercept = $intercept_flag,
            contrast = $contrast_expr, test = $(QuoteNode(test_sym)),
            reduced = $reduced_expr, genes = $genes_expr, min_count = $mincount_expr,
            shrink = $shrink_expr, alpha = $alpha_expr,
            cooks = $cooks_expr, independent = $indep_expr,
            replace = $replace_expr, min_replicates_for_replace = $minrep_expr,
            fitType = $fittype_expr)
    end
end

const _VST_KEYS = (:counts, :blind, :samples, :design)

"""
    @vst begin
        counts  = K
        blind   = true                # default; set false for a design-aware trend
        samples = coldata             # required only when blind = false
        design  = ~ batch + condition # required only when blind = false
    end

Variance-stabilizing transform in the DSL. Expands to a call to [`vst`](@ref).
"""
macro vst(block)
    (block isa Expr && block.head === :block) || error("@vst expects a begin … end block")
    kw = Dict{Symbol,Any}()
    for stmt in block.args
        stmt isa LineNumberNode && continue
        (stmt isa Expr && stmt.head === :(=)) || error("@vst: each line must be `key = value`")
        k = stmt.args[1]
        k in _VST_KEYS || error("@vst: unknown key `$k`; allowed keys are $_VST_KEYS")
        kw[k] = stmt.args[2]
    end
    haskey(kw, :counts) || error("@vst requires `counts = ...`")
    blind_expr = haskey(kw, :blind) ? esc(kw[:blind]) : true
    samples_expr = haskey(kw, :samples) ? esc(kw[:samples]) : :nothing
    design_expr = haskey(kw, :design) ?
        Expr(:vect, [Expr(:vect, [QuoteNode(s) for s in t]...) for t in _formula_terms(kw[:design])]...) :
        :nothing
    return quote
        vst($(esc(kw[:counts])); blind = $blind_expr, samples = $samples_expr, design = $design_expr)
    end
end
