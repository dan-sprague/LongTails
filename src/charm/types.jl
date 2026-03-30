# =============================================================================
# CHARM off-target detection: data types
# =============================================================================

"""
    CharmData

Preprocessed data for CHARM off-target analysis.
Contains count matrices, size factors, dose info, and dispersions
for both active and reference constructs.
"""
struct CharmData
    K_act::Matrix{Float64}           # samples × genes (active construct)
    K_ref::Matrix{Float64}           # samples × genes (reference construct)
    sf_act::Vector{Float64}          # size factors (active)
    sf_ref::Vector{Float64}          # size factors (reference)
    doses_act::Vector{Float64}       # per-sample dose (active)
    doses_ref::Vector{Float64}       # per-sample dose (reference)
    unique_doses::Vector{Float64}    # sorted unique dose levels
    logdoses::Vector{Float64}        # log2(dose + 1)
    dose_groups_act::Vector{Vector{Int}}  # sample indices per dose (active)
    dose_groups_ref::Vector{Vector{Int}}  # sample indices per dose (reference)
    gene_ids::Vector{String}
    gene_names::Vector{String}
    fi::Vector{Int}                  # indices of filtered (expressed) genes
    dispersions::Vector{Float64}     # per-filtered-gene NB dispersion (alpha)
    n_reps::Int                      # replicates per dose group
end

"""
    NMFResult

Non-negative matrix factorization of reference construct dose profiles.
W[g, k] = gene g's loading on factor k.
H[k, d] = factor k's dose profile at dose d.
"""
struct NMFResult
    W::Matrix{Float64}               # n_sig_genes × K
    H::Matrix{Float64}               # K × n_doses
    sig_gene_indices::Vector{Int}    # which genes (into fi) were used
    sig_gene_names::Vector{String}
end

"""
    SigmoidFit

Fitted 3PL sigmoid: frac = 1 + emax / (1 + exp(-(logdose - logec50)))
"""
struct SigmoidFit
    logec50::Float64
    emax::Float64
    hill::Float64                    # fixed at 1.0 for CHARM
    f_shape::Vector{Float64}         # sigmoid evaluated at each dose level
    frac_observed::Vector{Float64}   # observed fraction of baseline at each dose
end

"""
    EMResult

Output of the 3-class Laplace EM mixture model.
"""
struct EMResult
    pip_null::Vector{Float64}        # per-gene posterior prob of null class
    pip_charm::Vector{Float64}       # per-gene posterior prob of CHARM class
    pip_tox::Vector{Float64}         # per-gene posterior prob of toxicity class
    beta_charm::Vector{Float64}      # per-gene CHARM effect size (MAP)
    beta_tox::Vector{Float64}        # per-gene tox effect size (MAP)
    pi_null::Float64                 # mixture proportion: null
    pi_charm::Float64                # mixture proportion: CHARM
    pi_tox::Float64                  # mixture proportion: tox
    sigma2_charm::Float64            # learned prior variance on CHARM beta
    sigma2_tox::Float64              # learned prior variance on tox beta
    charm_shape::Vector{Float64}     # CHARM sigmoid shape used
    tox_shape::Vector{Float64}       # tox shape used (NMF factor)
end
