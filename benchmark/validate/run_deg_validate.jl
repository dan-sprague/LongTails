#!/usr/bin/env julia
# Compare @deg (Wald) against DESeq2 results() on the `hard` scenario.
# Run after: Rscript benchmark/validate/run_deseq2_validate.R hard
#            Rscript benchmark/validate/deg_validate.R
using LongTails, DelimitedFiles, Printf, Statistics

d = joinpath(@__DIR__, "hard")
rc(p) = (x = readdlm(p, ',', Any, '\n'; header = true); (x[1], vec(string.(x[2]))))

craw, _ = rc(joinpath(d, "counts.csv"))
gene_ids = string.(craw[:, 1])
K = round.(Int, Float64.(craw[:, 2:end]))                      # genes × samples
cd, cdh = rc(joinpath(d, "coldata.csv"))
condition = string.(cd[:, findfirst(==("condition"), cdh)])    # force categorical
levs = sort(unique(condition))
samples = (condition = condition,)

# Functional API (levels are data-dependent here, so not the literal macro form):
res = deg(K, samples; design = [:condition], intercept = true,
          contrast = (factor = :condition, num = levs[2], den = levs[1]),
          test = :Wald, genes = gene_ids)

draw, dh = rc(joinpath(d, "deseq2_deg.csv"))
function dcol(nm)
    j = findfirst(==(nm), dh)
    [v == "NA" ? NaN : Float64(v) for v in draw[:, j]]
end
d_l2fc = dcol("log2FoldChange"); d_stat = dcol("stat"); d_p = dcol("pvalue"); d_padj = dcol("padj")

m = isfinite.(res.log2FoldChange) .& isfinite.(d_l2fc) .&
    isfinite.(res.pvalue) .& isfinite.(d_p)
@printf("comparing %d genes (both finite)\n\n", sum(m))
@printf("log2FC    : max|Δ| = %.4f   corr = %.5f\n",
        maximum(abs.(res.log2FoldChange[m] .- d_l2fc[m])), cor(res.log2FoldChange[m], d_l2fc[m]))
@printf("Wald stat : max|Δ| = %.3f    corr = %.5f\n",
        maximum(abs.(res.stat[m] .- d_stat[m])), cor(res.stat[m], d_stat[m]))
lp_lt = -log10.(clamp.(res.pvalue[m], 1e-300, 1.0))
lp_de = -log10.(clamp.(d_p[m], 1e-300, 1.0))
@printf("-log10 p  : max|Δ| = %.3f    corr = %.5f\n", maximum(abs.(lp_lt .- lp_de)), cor(lp_lt, lp_de))

# significance concordance among comparable genes
ms = m .& isfinite.(d_padj)
sl = res.padj[ms] .< 0.05
sd = d_padj[ms] .< 0.05
@printf("\npadj<0.05 calls: LT=%d  DESeq2=%d  agree=%.1f%% (%d/%d)\n",
        sum(sl), sum(sd), 100 * mean(sl .== sd), sum(sl .== sd), length(sl))
