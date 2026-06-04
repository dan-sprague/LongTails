# =============================================================================
# Dose-level profile computation
# =============================================================================

"""
    dose_level_means(K, sf, dose_groups)

Compute normalized mean expression per dose group for all genes.
Returns matrix: n_genes × n_doses.
"""
function dose_level_means(K::Matrix{Float64}, sf::Vector{Float64},
                          dose_groups::Vector{Vector{Int}})
    n_genes = size(K, 2)
    n_doses = length(dose_groups)
    means = Matrix{Float64}(undef, n_genes, n_doses)

    @inbounds for di in 1:n_doses
        grp = dose_groups[di]
        n_rep = length(grp)
        for j in 1:n_genes
            s = 0.0
            for i in grp
                s += K[i, j] / sf[i]
            end
            means[j, di] = s / n_rep
        end
    end
    means
end

"""
    ref_normalized_profile(gene_idx, dm_act, dm_ref)

Compute reference-normalized dose profile for one gene.
Returns fraction of baseline at each dose.
"""
function ref_normalized_profile(gene_idx::Int,
                                dm_act::Matrix{Float64},
                                dm_ref::Matrix{Float64})
    n_doses = size(dm_act, 2)
    frac = Vector{Float64}(undef, n_doses)
    baseline_act = max(dm_act[gene_idx, 1], 0.5)
    baseline_ref = max(dm_ref[gene_idx, 1], 0.5)
    baseline_ratio = baseline_act / baseline_ref

    @inbounds for di in 1:n_doses
        act = dm_act[gene_idx, di]
        ref = max(dm_ref[gene_idx, di], 0.5)
        frac[di] = (act / ref) / baseline_ratio
    end
    frac
end

"""
    fold_change_matrix(dm, dose_groups; absolute=true)

Compute |log2 fold-change| relative to first dose for all genes.
Returns n_genes × n_doses matrix (non-negative if absolute=true).
"""
function fold_change_matrix(dm::Matrix{Float64}; absolute::Bool=true)
    n_genes, n_doses = size(dm)
    fc = Matrix{Float64}(undef, n_genes, n_doses)

    @inbounds for j in 1:n_genes
        baseline = max(dm[j, 1], 0.5)
        for di in 1:n_doses
            lfc = log2(max(dm[j, di], 0.5) / baseline)
            fc[j, di] = absolute ? abs(lfc) : lfc
        end
    end
    fc
end
