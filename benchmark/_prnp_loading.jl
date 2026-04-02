include(joinpath(@__DIR__, "load_pmjtdj.jl"))
include(joinpath(@__DIR__, "charm_mixture.jl"))

using CSV, DataFrames, Statistics, Random, Printf

nc_173_df = CSV.read(joinpath(@__DIR__, "export_nc_173.csv"), DataFrame)
meta_173 = CSV.read(joinpath(@__DIR__, "export_meta_173.csv"), DataFrame)
gene_meta = CSV.read(joinpath(@__DIR__, "export_gene_meta.csv"), DataFrame)

nc_173 = Matrix(nc_173_df[:, 2:end])'
moi_173 = Float64.(meta_173.MOI)
gene_names_r = String.(gene_meta.gene_name)
n_genes_r = length(gene_names_r)
dose_groups_173 = [findall(moi_173 .== d) for d in unique_doses]
n_d = length(unique_doses)

dm_173 = zeros(n_genes_r, n_d)
for (di, grp) in enumerate(dose_groups_173)
    for gi in 1:n_genes_r
        dm_173[gi, di] = mean(nc_173[i, gi] for i in grp)
    end
end

sig_idx = Int[]
for gi in 1:n_genes_r
    baseline = max(dm_173[gi, 1], 0.5)
    baseline < 5.0 && continue
    any(abs(log2(max(dm_173[gi, di], 0.5) / baseline)) > 0.5 for di in 2:n_d) && push!(sig_idx, gi)
end

fc_mat = zeros(length(sig_idx), n_d)
for (row, gi) in enumerate(sig_idx)
    baseline = max(dm_173[gi, 1], 0.5)
    for di in 1:n_d
        fc_mat[row, di] = abs(log2(max(dm_173[gi, di], 0.5) / baseline))
    end
end

K = 2; rng = MersenneTwister(42); n_g = size(fc_mat, 1)
W = abs.(randn(rng, n_g, K)); H = abs.(randn(rng, K, n_d))
for _ in 1:500
    for k in 1:K, d in 1:n_d
        num = 0.0; den = 0.0
        for g in 1:n_g
            wh = sum(W[g, kk] * H[kk, d] for kk in 1:K)
            num += W[g, k] * fc_mat[g, d]; den += W[g, k] * wh
        end
        H[k, d] *= num / max(den, 1e-10)
    end
    for g in 1:n_g, k in 1:K
        num = 0.0; den = 0.0
        for d in 1:n_d
            wh = sum(W[g, kk] * H[kk, d] for kk in 1:K)
            num += fc_mat[g, d] * H[k, d]; den += wh * H[k, d]
        end
        W[g, k] *= num / max(den, 1e-10)
    end
end

for k in 1:K
    s = maximum(H[k, :]); s > 0 && (H[k, :] ./= s; W[:, k] .*= s)
end

h_ratio = [H[k, end] / max(mean(H[k, 1:end-1]), 1e-10) for k in 1:K]
charm_k = argmin(h_ratio)
if charm_k != 1; W = W[:, [charm_k, 3-charm_k]]; H = H[[charm_k, 3-charm_k], :]; end

prnp_row = findfirst(i -> gene_names_r[sig_idx[i]] == "PRNP", 1:n_g)
col_sum_charm = sum(W[:, 1])
col_sum_tox = sum(W[:, 2])

@printf("PRNP raw loading: CHARM=%.3f, Tox=%.3f\n", W[prnp_row, 1], W[prnp_row, 2])
@printf("PRNP fraction of CHARM factor total: %.4f (%.2f%%)\n",
    W[prnp_row, 1] / col_sum_charm, 100 * W[prnp_row, 1] / col_sum_charm)
@printf("CHARM factor total loading: %.1f across %d genes\n", col_sum_charm, n_g)

order = sortperm(W[:, 1], rev=true)
println("\nTop 15 by CHARM loading:")
for i in 1:15
    g = order[i]
    gname = gene_names_r[sig_idx[g]]
    prop = W[g, 1] / (W[g, 1] + W[g, 2])
    @printf("  %2d. %-15s  w_charm=%6.3f  (%5.2f%% of total)  w_charm/(w_charm+w_tox)=%.2f\n",
        i, gname, W[g, 1], 100*W[g, 1]/col_sum_charm, prop)
end

order_tox = sortperm(W[:, 2], rev=true)
println("\nTop 10 by Tox loading:")
for i in 1:10
    g = order_tox[i]
    gname = gene_names_r[sig_idx[g]]
    prop = W[g, 2] / (W[g, 1] + W[g, 2])
    @printf("  %2d. %-15s  w_tox=%6.3f  (%5.2f%% of total)  w_tox/(w_charm+w_tox)=%.2f\n",
        i, gname, W[g, 2], 100*W[g, 2]/col_sum_tox, prop)
end
