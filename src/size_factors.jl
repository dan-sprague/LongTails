# =============================================================================
# DESeq2 median-of-ratios size factor estimation
# =============================================================================

"""
    estimate_size_factors(K::Matrix{<:Real})

DESeq2's median-of-ratios normalization.
Input: n_samples × n_genes count matrix.
Returns: vector of size factors (length n_samples).
"""
function estimate_size_factors(K::Matrix{<:Real})
    n_samples, n_genes = size(K)

    # Log geometric mean per gene (across samples)
    # Genes with any zero get -Inf (excluded from median)
    log_geo_means = Vector{Float64}(undef, n_genes)
    @inbounds for j in 1:n_genes
        s = 0.0
        all_pos = true
        for i in 1:n_samples
            if K[i, j] > 0
                s += log(Float64(K[i, j]))
            else
                all_pos = false
                break
            end
        end
        log_geo_means[j] = all_pos ? s / n_samples : -Inf
    end

    # Per-sample: median of log(count / geomean) over genes with finite geomean
    log_sf = Vector{Float64}(undef, n_samples)
    ratios_buf = Vector{Float64}(undef, n_genes)  # reused per sample
    for i in 1:n_samples
        nr = 0
        @inbounds for j in 1:n_genes
            if isfinite(log_geo_means[j]) && K[i, j] > 0
                nr += 1
                ratios_buf[nr] = log(Float64(K[i, j])) - log_geo_means[j]
            end
        end
        log_sf[i] = nr > 0 ? _median(view(ratios_buf, 1:nr)) : 0.0
    end

    # Exponentiate and normalize (geometric mean of sf = 1)
    sf = exp.(log_sf)
    geo = exp(sum(log, sf) / n_samples)
    sf ./= geo

    return sf
end
