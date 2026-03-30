#!/usr/bin/env julia
# Monotone ordering probability for dose-response filtering.
#
# For gene g with 6 dose groups in the active construct, compute:
#
#   P(Ȳ₁ > Ȳ₂ > … > Ȳ₆) = ∏ᵢ₌₁⁵ Φ((μ̂ᵢ - μ̂ᵢ₊₁) / √(v̂ᵢ + v̂ᵢ₊₁))
#
# where v̂ᵢ = (μ̂ᵢ + α̂ μ̂ᵢ²) / nᵢ  is the NB variance of the group mean.
#
# Genes with large monotone effect (like PRNP) → probability ≈ 1.
# Flat/noisy genes → probability ≈ 1/6! = 1/720 (or 1/32 from product form).

using Statistics: mean, var
using SpecialFunctions: erfc
include(joinpath(@__DIR__, "load_pmjtdj.jl"))

# Standard normal CDF
Φ(x) = 0.5 * erfc(-x / √2)

"""
    monotone_decrease_prob(group_means, group_vars)

Probability that observed group means are monotonically decreasing,
given true means `group_means` and variances `group_vars` of each group mean.

Returns the product ∏ Φ((μᵢ - μᵢ₊₁) / √(vᵢ + vᵢ₊₁)) over consecutive pairs.
"""
function monotone_decrease_prob(group_means, group_vars)
    p = 1.0
    for i in 1:(length(group_means) - 1)
        δ = group_means[i] - group_means[i+1]
        se = sqrt(group_vars[i] + group_vars[i+1])
        se < 1e-12 && continue
        p *= Φ(δ / se)
    end
    return p
end

# ══════════════════════════════════════════════════════════════════════════════
# Data loading (same as gam_charm_julia.jl)
# ══════════════════════════════════════════════════════════════════════════════

lut = load_lut()
gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
disp_map = load_dispersions()
n_genes = length(gene_ids)

act_nums = sort([n for (n, s) in lut if s.construct == "PRNP173"])
ref_nums = sort([n for (n, s) in lut if s.construct == "PRNP183"])
K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)
K_ref = build_count_matrix(ref_nums, col_nums, count_cols, lines)
doses_act = Float64[lut[n].moi for n in act_nums]
doses_ref = Float64[lut[n].moi for n in ref_nums]

# Size factors
function compute_sf(K)
    n_s, n_g = size(K)
    lc = log.(K .+ 1.0)
    gm = exp.(vec(sum(lc, dims=1) ./ n_s))
    r = (K .+ 1.0) ./ gm'
    s = vec(mapslices(row -> (sr = sort(row); sr[(length(sr)+1)÷2]), r, dims=2))
    s ./= exp(sum(log, s) / n_s)
    s
end

sf_act = compute_sf(K_act)
sf_ref = compute_sf(K_ref)
ns_act = length(doses_act)

# Gene filter: mean control count >= 10
ctrl_idx = findall(doses_act .== 0.0)
ctrl_mean = Float64[sum(K_act[i, j] for i in ctrl_idx) / length(ctrl_idx) for j in 1:n_genes]
gene_mask = ctrl_mean .>= 10.0
fi = findall(gene_mask)
nf = length(fi)
println("Genes passing filter: $nf / $n_genes")

# ══════════════════════════════════════════════════════════════════════════════
# Compute monotone decrease probability for each gene (active construct)
# ══════════════════════════════════════════════════════════════════════════════

unique_doses = sort(unique(doses_act))
n_doses = length(unique_doses)
dose_groups = [findall(doses_act .== d) for d in unique_doses]

mono_prob = zeros(nf)
mono_prob_contrast = zeros(nf)

for idx in 1:nf
    j = fi[idx]

    # Normalized counts per sample
    y_act = Float64[K_act[i, j] / sf_act[i] for i in 1:ns_act]

    # Group means and NB variance of the group mean
    α = get(disp_map, gene_ids[j], 0.1)  # gene-level dispersion

    gm_act = zeros(n_doses)
    gv_act = zeros(n_doses)
    for (di, grp) in enumerate(dose_groups)
        μ̂ = mean(y_act[grp])
        gm_act[di] = μ̂
        # Var(Ȳ) = (μ + α*μ²) / n  [NB variance of the mean]
        gv_act[di] = (μ̂ + α * μ̂^2) / length(grp)
    end

    mono_prob[idx] = monotone_decrease_prob(gm_act, gv_act)

    # Also compute contrast: active monotone decrease minus reference
    y_ref = Float64[K_ref[i, j] / sf_ref[i] for i in 1:length(doses_ref)]
    dose_groups_ref = [findall(doses_ref .== d) for d in unique_doses]

    gm_ref = zeros(n_doses)
    gv_ref = zeros(n_doses)
    for (di, grp) in enumerate(dose_groups_ref)
        μ̂ = mean(y_ref[grp])
        gm_ref[di] = μ̂
        gv_ref[di] = (μ̂ + α * μ̂^2) / length(grp)
    end

    # Contrast: probability that (active - reference) means are decreasing
    # i.e., the dose-response gap widens monotonically
    contrast_means = gm_act .- gm_ref
    contrast_vars = gv_act .+ gv_ref
    mono_prob_contrast[idx] = monotone_decrease_prob(contrast_means, contrast_vars)
end

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

# Rank by monotone probability (active construct only)
order_act = sortperm(mono_prob, rev=true)
order_contrast = sortperm(mono_prob_contrast, rev=true)

using Printf

println("\n" * "="^90)
println("TOP GENES BY MONOTONE DECREASE PROBABILITY (active construct)")
@printf("%-5s %-15s %12s %12s %4s\n",
        "Rank", "Gene", "P(monotone)", "P(contrast)", "TP")
println("-"^90)
for (rank, idx) in enumerate(order_act[1:min(50, nf)])
    g = gene_names[fi[idx]]
    tp = g in TPS ? "***" : ""
    @printf("%-5d %-15s %12.6f %12.6f %4s\n",
            rank, g, mono_prob[idx], mono_prob_contrast[idx], tp)
end

println("\n" * "="^90)
println("TOP GENES BY MONOTONE CONTRAST PROBABILITY (active - reference)")
@printf("%-5s %-15s %12s %12s %4s\n",
        "Rank", "Gene", "P(contrast)", "P(active)", "TP")
println("-"^90)
for (rank, idx) in enumerate(order_contrast[1:min(50, nf)])
    g = gene_names[fi[idx]]
    tp = g in TPS ? "***" : ""
    @printf("%-5d %-15s %12.6f %12.6f %4s\n",
            rank, g, mono_prob_contrast[idx], mono_prob[idx], tp)
end

println("\n" * "="^60)
println("KNOWN TRUE POSITIVES")
for gene in TPS
    gidx = findfirst(==(gene), gene_names)
    isnothing(gidx) && continue
    idx = findfirst(==(gidx), fi)
    isnothing(idx) && continue
    act_rank = findfirst(==(idx), order_act)
    con_rank = findfirst(==(idx), order_contrast)
    @printf("  %-10s  P(mono)=%.6f  rank=%d/%d  |  P(contrast)=%.6f  rank=%d/%d\n",
            gene, mono_prob[idx], act_rank, nf,
            mono_prob_contrast[idx], con_rank, nf)
end

# Distribution summary
println("\n── Distribution ──")
for thresh in [0.99, 0.95, 0.90, 0.50]
    n_above = count(mono_prob .>= thresh)
    @printf("P(monotone, active) >= %.2f: %d genes\n", thresh, n_above)
end
for thresh in [0.99, 0.95, 0.90, 0.50]
    n_above = count(mono_prob_contrast .>= thresh)
    @printf("P(monotone, contrast) >= %.2f: %d genes\n", thresh, n_above)
end
