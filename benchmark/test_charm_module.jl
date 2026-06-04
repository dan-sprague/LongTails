#!/usr/bin/env julia
# Verify: refactored charm module produces same results as charm_mixture.jl

using Printf
using Statistics: mean
push!(LOAD_PATH, joinpath(@__DIR__, ".."))
using LongTails

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

t0 = time()

# Load data using existing loader (mimicking what charm_mixture.jl does)
lut = load_lut()
gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
disp_map_raw = load_dispersions()

act_nums = sort([n for (n,s) in lut if s.construct == "PRNP173"])
ref_nums = sort([n for (n,s) in lut if s.construct == "PRNP183"])
K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)
K_ref = build_count_matrix(ref_nums, col_nums, count_cols, lines)
doses_act = Float64[lut[n].moi for n in act_nums]
doses_ref = Float64[lut[n].moi for n in ref_nums]

unique_doses = sort(unique(doses_act))
logdoses = log2.(unique_doses .+ 1.0)
dose_groups_act = [findall(doses_act .== d) for d in unique_doses]
dose_groups_ref = [findall(doses_ref .== d) for d in unique_doses]
n_reps = length(dose_groups_act[1])

sf_act = estimate_size_factors(round.(Int, K_act))
sf_ref = estimate_size_factors(round.(Int, K_ref))

# Filter
ctrl_idx = findall(doses_act .== 0.0)
fi = Int[]
for j in 1:length(gene_ids)
    mean(K_act[i, j] for i in ctrl_idx) >= 10 || continue
    haskey(disp_map_raw, gene_ids[j]) || continue
    push!(fi, j)
end

dispersions = Float64[disp_map_raw[gene_ids[gi]] for gi in fi]

data = CharmData(K_act, K_ref, sf_act, sf_ref, doses_act, doses_ref,
                 unique_doses, logdoses, dose_groups_act, dose_groups_ref,
                 gene_ids, gene_names, fi, dispersions, n_reps)

@printf("Loaded: %d genes, %d filtered, %d active samples\n",
        length(gene_ids), length(fi), size(K_act, 1))

# Step 1: CHARM shape from PRNP
prnp_idx = findfirst(==(findfirst(==("PRNP"), gene_names)), fi)
sigmoid_fit = fit_charm_shape(data, prnp_idx)

@printf("\nCHARM shape (PRNP): EC50 = %.0f MOI, emax = %.3f\n",
        2^sigmoid_fit.logec50 - 1, sigmoid_fit.emax)
@printf("  f_charm: %s\n", join([@sprintf("%.3f", f) for f in sigmoid_fit.f_shape], ", "))

# Step 2: Tox shapes from NMF on 183
nmf = learn_tox_shapes(data; K=2, min_lfc=0.5)

@printf("\nNMF: %d dose-responsive genes in 183\n", length(nmf.sig_gene_indices))
for k in 1:size(nmf.H, 1)
    @printf("  Factor %d: %s (peak at dose %d)\n", k,
            join([@sprintf("%.3f", nmf.H[k, d]) for d in 1:length(unique_doses)], ", "),
            argmax(nmf.H[k, :]))
end

# Step 3: EM mixture
# Use first NMF factor (128k-dominant) as tox shape
tox_shape = nmf.H[1, :]

result = em_mixture(data, sigmoid_fit.f_shape, tox_shape; n_em=5,
    progress=(em, pn, pc, pt, t) -> @printf("  EM %d: π=(%.4f, %.4f, %.4f) (%.1fs)\n", em, pn, pc, pt, t))

@printf("\nFinal: π = (%.4f, %.4f, %.4f)\n", result.pi_null, result.pi_charm, result.pi_tox)
@printf("PIP_charm > 0.5:  %d\n", count(result.pip_charm .> 0.5))
@printf("PIP_charm > 0.9:  %d\n", count(result.pip_charm .> 0.9))
@printf("PIP_charm > 0.95: %d\n", count(result.pip_charm .> 0.95))
@printf("PIP_tox > 0.5:    %d\n", count(result.pip_tox .> 0.5))

# Check TPs
TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]
println("\nKNOWN TRUE POSITIVES:")
for gene in TPS
    gidx = findfirst(==(gene), gene_names)
    isnothing(gidx) && continue
    idx = findfirst(==(gidx), fi)
    isnothing(idx) && continue
    cls = result.pip_charm[idx] > 0.5 ? "CHARM" : (result.pip_tox[idx] > 0.5 ? "TOX" : "null")
    @printf("  %-10s  PIP_charm=%.4f  PIP_tox=%.4f  β_charm=%.3f  → %s\n",
            gene, result.pip_charm[idx], result.pip_tox[idx], result.beta_charm[idx], cls)
end

@printf("\nTotal time: %.1fs\n", time() - t0)
