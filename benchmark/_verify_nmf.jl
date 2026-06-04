#!/usr/bin/env julia
# Verify: is the NMF "tox" factor actually tox or CHARM?
# Compare dose profiles in 173 vs 183 for top genes in each factor.

using CSV, DataFrames, Statistics, Printf

# Load R exports
nc_173 = Matrix(CSV.read(joinpath(@__DIR__, "export_nc_173.csv"), DataFrame)[:, 2:end])
nc_183 = Matrix(CSV.read(joinpath(@__DIR__, "export_nc_183.csv"), DataFrame)[:, 2:end])
moi_173 = Float64.(CSV.read(joinpath(@__DIR__, "export_meta_173.csv"), DataFrame).MOI)
moi_183 = Float64.(CSV.read(joinpath(@__DIR__, "export_meta_183.csv"), DataFrame).MOI)
gene_names_r = String.(CSV.read(joinpath(@__DIR__, "export_gene_meta.csv"), DataFrame).gene_name)

# nc is genes × samples (rows = genes)
unique_doses = sort(unique(moi_173))
n_d = length(unique_doses)
dg_173 = [findall(moi_173 .== d) for d in unique_doses]
dg_183 = [findall(moi_183 .== d) for d in unique_doses]
n_genes = size(nc_173, 1)

# Dose-level means for all genes (vectorized)
dm_173 = hcat([vec(mean(nc_173[:, g], dims=2)) for g in dg_173]...)  # n_genes × n_doses... no
# Actually: nc_173 is genes × samples. For each dose group, mean across samples.
dm_173 = zeros(n_genes, n_d)
dm_183 = zeros(n_genes, n_d)
for di in 1:n_d
    dm_173[:, di] = vec(mean(nc_173[:, dg_173[di]], dims=2))
    dm_183[:, di] = vec(mean(nc_183[:, dg_183[di]], dims=2))
end

# Print profiles for key genes
function print_profile(gname)
    gi = findfirst(==(gname), gene_names_r)
    isnothing(gi) && (println("  $gname not found"); return)
    b173 = max(dm_173[gi, 1], 0.5)
    b183 = max(dm_183[gi, 1], 0.5)
    @printf("  %-8s %10s %10s %10s %10s\n", "MOI", "173", "183", "LFC_173", "LFC_183")
    for di in 1:n_d
        d = unique_doses[di]
        dl = d == 0 ? "0" : d == 500 ? "0.5k" : "$(Int(d÷1000))k"
        lfc173 = log2(max(dm_173[gi, di], 0.5) / b173)
        lfc183 = log2(max(dm_183[gi, di], 0.5) / b183)
        @printf("  %-8s %10.1f %10.1f %10.3f %10.3f\n", dl, dm_173[gi, di], dm_183[gi, di], lfc173, lfc183)
    end
end

for gene in ["PRNP", "CXCL6", "CXCL1", "IL1B", "TFPI2", "CHRDL1", "CPA4", "THBS2"]
    println("\n$gene:")
    print_profile(gene)
end

# Quick NMF to identify top genes per factor
using Random: MersenneTwister

sig_idx = findall(1:n_genes) do gi
    b = max(dm_173[gi, 1], 0.5)
    b >= 5.0 && any(abs(log2(max(dm_173[gi, di], 0.5) / b)) > 0.5 for di in 2:n_d)
end

fc = zeros(length(sig_idx), n_d)
for (row, gi) in enumerate(sig_idx)
    b = max(dm_173[gi, 1], 0.5)
    for di in 1:n_d
        fc[row, di] = abs(log2(max(dm_173[gi, di], 0.5) / b))
    end
end

K = 2; n_g = length(sig_idx)
rng = MersenneTwister(42)
W = abs.(randn(rng, n_g, K)); H = abs.(randn(rng, K, n_d))

for _ in 1:500
    # Update H
    WtX = W' * fc        # K × n_d
    WtWH = W' * W * H    # K × n_d
    H .*= WtX ./ max.(WtWH, 1e-10)
    # Update W
    XHt = fc * H'         # n_g × K
    WHHt = W * (H * H')   # n_g × K
    W .*= XHt ./ max.(WHHt, 1e-10)
end

for k in 1:K
    s = maximum(H[k, :]); s > 0 && (H[k, :] ./= s; W[:, k] .*= s)
end

h_ratio = [H[k, end] / max(mean(H[k, 1:end-1]), 1e-10) for k in 1:K]
charm_k = argmin(h_ratio); tox_k = argmax(h_ratio)
if charm_k != 1; W = W[:, [charm_k, tox_k]]; H = H[[charm_k, tox_k], :]; end

println("\n\n══ NMF H matrix ══")
for (k, label) in enumerate(["CHARM", "Tox"])
    @printf("  %s: %s\n", label, join([@sprintf("%.3f", H[k,d]) for d in 1:n_d], "  "))
end

# Top 10 per factor: show 173 vs 183 LFC at 128k
println("\n══ Top 10 CHARM-factor genes: 173 vs 183 at 128k ══")
@printf("  %-15s %8s %8s %8s\n", "Gene", "w_charm", "LFC_173", "LFC_183")
for g in sortperm(W[:, 1], rev=true)[1:10]
    gi = sig_idx[g]
    b173 = max(dm_173[gi, 1], 0.5); b183 = max(dm_183[gi, 1], 0.5)
    lfc173 = log2(max(dm_173[gi, end], 0.5) / b173)
    lfc183 = log2(max(dm_183[gi, end], 0.5) / b183)
    @printf("  %-15s %8.3f %8.3f %8.3f\n", gene_names_r[gi], W[g, 1], lfc173, lfc183)
end

println("\n══ Top 10 Tox-factor genes: 173 vs 183 at 128k ══")
@printf("  %-15s %8s %8s %8s\n", "Gene", "w_tox", "LFC_173", "LFC_183")
for g in sortperm(W[:, 2], rev=true)[1:10]
    gi = sig_idx[g]
    b173 = max(dm_173[gi, 1], 0.5); b183 = max(dm_183[gi, 1], 0.5)
    lfc173 = log2(max(dm_173[gi, end], 0.5) / b173)
    lfc183 = log2(max(dm_183[gi, end], 0.5) / b183)
    @printf("  %-15s %8.3f %8.3f %8.3f\n", gene_names_r[gi], W[g, 2], lfc173, lfc183)
end
