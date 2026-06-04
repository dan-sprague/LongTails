#!/usr/bin/env julia
# Validate LongTails DEG parity features (Wald+Cook's+filtering, apeGLM, VST)
# against DESeq2 on the `hard` scenario.
# Run after: Rscript benchmark/validate/run_deseq2_validate.R hard
#            Rscript benchmark/validate/deg_full_validate.R
using LongTails, DelimitedFiles, Printf, Statistics

d = joinpath(@__DIR__, "hard")
rc(p) = (x = readdlm(p, ',', Any, '\n'; header = true); (x[1], vec(string.(x[2]))))
craw, _ = rc(joinpath(d, "counts.csv"))
gene_ids = string.(craw[:, 1])
K = round.(Int, Float64.(craw[:, 2:end]))
cd, cdh = rc(joinpath(d, "coldata.csv"))
condition = string.(cd[:, findfirst(==("condition"), cdh)])
levs = sort(unique(condition))
samples = (condition = condition,)
contrast = (factor = :condition, num = levs[2], den = levs[1])

dcols(file) = (r = rc(file); (r[1], r[2]))
function getcol(raw, hdr, nm)
    j = findfirst(==(nm), hdr)
    [v == "NA" ? NaN : Float64(v) for v in raw[:, j]]
end

# --- P2: Wald + Cook's + independent filtering ---
res = deg(K, samples; design = [:condition], contrast = contrast, test = :Wald,
          cooks = true, independent = true, genes = gene_ids)
draw, dh = dcols(joinpath(d, "deseq2_deg.csv"))
d_pval = getcol(draw, dh, "pvalue"); d_padj = getcol(draw, dh, "padj")

println("=== P2: Cook's + independent filtering vs DESeq2 ===")
na_lt = isnan.(res.pvalue); na_de = isnan.(d_pval)
@printf("Cook's pvalue=NA:  LT=%d  DESeq2=%d  agree=%.1f%%\n",
        sum(na_lt), sum(na_de), 100 * mean(na_lt .== na_de))
padjna_lt = isnan.(res.padj); padjna_de = isnan.(d_padj)
@printf("padj=NA (filtered): LT=%d  DESeq2=%d  agree=%.1f%%\n",
        sum(padjna_lt), sum(padjna_de), 100 * mean(padjna_lt .== padjna_de))
both = .!padjna_lt .& .!padjna_de
@printf("padj (both non-NA, n=%d): max|Δ|=%.4f  corr=%.5f\n",
        sum(both), maximum(abs.(res.padj[both] .- d_padj[both])), cor(res.padj[both], d_padj[both]))
sig_lt = (.!padjna_lt) .& (res.padj .< 0.05)
sig_de = (.!padjna_de) .& (d_padj .< 0.05)
@printf("padj<0.05 calls: LT=%d  DESeq2=%d  agree=%.1f%%\n",
        sum(sig_lt), sum(sig_de), 100 * mean(sig_lt .== sig_de))

# --- P1: apeGLM shrinkage ---
shr = deg(K, samples; design = [:condition], contrast = contrast, test = :Wald, shrink = true)
araw, ah = dcols(joinpath(d, "deseq2_apeglm.csv"))
a_l2fc = getcol(araw, ah, "log2FoldChange")
m = isfinite.(shr.log2FoldChange) .& isfinite.(a_l2fc)
println("\n=== P1: apeGLM shrunken log2FC vs DESeq2 lfcShrink(apeglm) ===")
@printf("n=%d  max|Δ|=%.4f  median|Δ|=%.4f  corr=%.5f\n",
        sum(m), maximum(abs.(shr.log2FoldChange[m] .- a_l2fc[m])),
        median(abs.(shr.log2FoldChange[m] .- a_l2fc[m])), cor(shr.log2FoldChange[m], a_l2fc[m]))

# --- P4: VST ---
V = vst(K; blind = true)
vraw, vh = rc(joinpath(d, "deseq2_vst.csv"))
Vd = Float64.(vraw[:, 2:end])
println("\n=== P4: VST vs DESeq2 varianceStabilizingTransformation ===")
@printf("max|Δ|=%.4f  median|Δ|=%.5f  corr=%.6f\n",
        maximum(abs.(V .- Vd)), median(abs.(V .- Vd)), cor(vec(V), vec(Vd)))
