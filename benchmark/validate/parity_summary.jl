#!/usr/bin/env julia
# P5: PyDESeq2-Fig.1A-style concordance summary for LongTails vs DESeq2 on the
# `hard` scenario. Classifies each gene as up / none / down (padj<0.05 & |log2FC|≥1)
# under each tool and reports the agreement table, plus a DEG-pipeline speed line.
# Run after run_deseq2_validate.R hard + deg_full_validate.R.
using LongTails, DelimitedFiles, Printf, Statistics

d = joinpath(@__DIR__, "hard")
rc(p) = (x = readdlm(p, ',', Any, '\n'; header = true); (x[1], vec(string.(x[2]))))
craw, _ = rc(joinpath(d, "counts.csv"))
gene_ids = string.(craw[:, 1]); K = round.(Int, Float64.(craw[:, 2:end]))
cd, cdh = rc(joinpath(d, "coldata.csv"))
condition = string.(cd[:, findfirst(==("condition"), cdh)]); levs = sort(unique(condition))

res = deg(K, (condition = condition,); design = [:condition],
          contrast = (factor = :condition, num = levs[2], den = levs[1]), genes = gene_ids)

draw, dh = rc(joinpath(d, "deseq2_deg.csv"))
dc(nm) = (j = findfirst(==(nm), dh); [v == "NA" ? NaN : Float64(v) for v in draw[:, j]])
d_l2fc = dc("log2FoldChange"); d_padj = dc("padj")

cls(l2fc, padj) = (isnan(padj) || padj >= 0.05 || abs(l2fc) < 1) ? 2 : (l2fc > 0 ? 1 : 3)
lt = [cls(res.log2FoldChange[i], res.padj[i]) for i in eachindex(gene_ids)]
de = [cls(d_l2fc[i], d_padj[i]) for i in eachindex(gene_ids)]

lab = ["up", "none", "down"]
M = [count(i -> lt[i] == a && de[i] == b, eachindex(lt)) for a in 1:3, b in 1:3]
println("Concordance (padj<0.05 & |log2FC|≥1), rows = LongTails, cols = DESeq2:")
@printf("%8s %8s %8s %8s\n", "", "DE:up", "DE:none", "DE:down")
for a in 1:3
    @printf("LT:%-5s %8d %8d %8d\n", lab[a], M[a, 1], M[a, 2], M[a, 3])
end
agree = sum(M[i, i] for i in 1:3) / sum(M)
@printf("\nexact-class agreement: %.2f%%  (%d / %d genes)\n", 100agree, sum(M[i,i] for i in 1:3), sum(M))

# DEG-pipeline speed (warm)
deg(K, (condition = condition,); design = [:condition],
    contrast = (factor = :condition, num = levs[2], den = levs[1]))   # warmup
best = Inf
for _ in 1:3
    t = @elapsed deg(K, (condition = condition,); design = [:condition],
                     contrast = (factor = :condition, num = levs[2], den = levs[1]))
    global best = min(best, t)
end
@printf("LongTails full DEG (size factors→dispersions→Wald→Cook's→filter): %.2f s on %d genes × %d samples\n",
        best, size(K, 1), size(K, 2))
