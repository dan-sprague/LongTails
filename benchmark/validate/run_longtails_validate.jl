#!/usr/bin/env julia
# LongTails dispersion validation harness — counterpart to run_deseq2_validate.R.
#
# Reads the IDENTICAL counts + model matrix + size factors that DESeq2 used,
# runs the LongTails dispersion pipeline, and diffs each stage against the
# DESeq2 intermediates (deseq2_disp.csv / deseq2_scalars.csv).
#
# Usage: julia --project=. benchmark/validate/run_longtails_validate.jl

using LongTails
using DelimitedFiles
using Printf
using Statistics

const SCENARIO = isempty(ARGS) ? "easy" : ARGS[1]
const VDIR = joinpath(@__DIR__, SCENARIO)
@printf("=== scenario: %s ===\n", SCENARIO)

readcsv_h(path) = (d = readdlm(path, ',', Any, '\n'; header=true); (d[1], vec(string.(d[2]))))

# ---- load DESeq2 inputs (so the comparison isolates the dispersion math) ----
craw, chdr = readcsv_h(joinpath(VDIR, "counts.csv"))
gene_ids = string.(craw[:, 1])
counts_gxs = Float64.(craw[:, 2:end])          # genes x samples
K = permutedims(counts_gxs)                     # samples x genes (LongTails layout)

mm_raw, _ = readcsv_h(joinpath(VDIR, "model_matrix.csv"))
X = Float64.(mm_raw)                            # samples x params

sf_raw, _ = readcsv_h(joinpath(VDIR, "size_factors.csv"))
sf_deseq = Float64.(sf_raw[:, 2])

n_samples, n_genes = size(K)
@printf("Loaded %d genes x %d samples; model matrix %d x %d\n",
        n_genes, n_samples, size(X, 1), size(X, 2))

# ---- size factors: our estimate vs DESeq2 ----
sf_lt = estimate_size_factors(K)
sf_reldiff = maximum(abs.(sf_lt .- sf_deseq) ./ sf_deseq)
@printf("\n[size factors]  max |reldiff| vs DESeq2 = %.3e\n", sf_reldiff)

# ---- run LongTails dispersion pipeline on DESeq2's size factors ----
res = estimate_dispersions(K, X, sf_deseq)

# ---- load DESeq2 intermediates ----
draw, dhdr = readcsv_h(joinpath(VDIR, "deseq2_disp.csv"))
dcol(name) = Float64.(draw[:, findfirst(==(name), vec(string.(dhdr)))])
d_geneEst = dcol("dispGeneEst")
d_fit     = dcol("dispFit")
d_map     = dcol("dispMAP")
d_final   = dcol("dispersion")
d_outl    = Int.(round.(dcol("dispOutlier")))

sraw, shdr = readcsv_h(joinpath(VDIR, "deseq2_scalars.csv"))
sval(name) = Float64(sraw[1, findfirst(==(name), vec(string.(shdr)))])
a0_d, a1_d = sval("asymptDisp"), sval("extraPois")
dispPriorVar_d, varLogDispEsts_d = sval("dispPriorVar"), sval("varLogDispEsts")

# ---- comparison helpers ----
function logratio_stats(label, lt, de; floor=1e-6)
    mask = (de .>= floor) .& (lt .>= floor) .& isfinite.(lt) .& isfinite.(de)
    lr = abs.(log.(lt[mask]) .- log.(de[mask]))
    pe = cor(log.(lt[mask]), log.(de[mask]))
    @printf("[%-12s] genes=%d  median|Δlog|=%.4f  p90=%.4f  max=%.4f  corr(log)=%.5f\n",
            label, sum(mask), median(lr), quantile(lr, 0.90), maximum(lr), pe)
    return median(lr)
end

println("\n=== stage-by-stage agreement (|Δlog| = |log(LT) - log(DESeq2)|) ===")
logratio_stats("baseMean", res.baseMeans, dcol("baseMean"))
logratio_stats("dispGeneEst", res.α_mle, d_geneEst)

# trend
@printf("\n[trend] LongTails a0=%.5f a1=%.4f   DESeq2 a0=%.5f a1=%.4f\n",
        res.a0, res.a1, a0_d, a1_d)
lt_fit = [LongTails.dispersion_trend(res.baseMeans[j], res.a0, res.a1) for j in 1:n_genes]
logratio_stats("dispFit", lt_fit, d_fit)

logratio_stats("dispMAP", res.α_map, d_map)
logratio_stats("dispFinal", res.α_final, d_final)

# scalars
mP = Int(sval("m")); pP = Int(sval("p"))
@printf("\n[scalars] dispPriorVar:   LT=%.4f  DESeq2=%.4f\n", res.σ²_prior, dispPriorVar_d)
@printf("          varLogDispEsts: LT=%.4f  DESeq2=%.4f   (trigamma((m-p)/2)=%.4f, m=%d p=%d)\n",
        res.varLogDispEsts, varLogDispEsts_d, LongTails._trigamma((mP - pP) / 2), mP, pP)

# outliers
lt_outl = Int.(res.outliers)
@printf("\n[outliers] LongTails=%d  DESeq2=%d  agree=%d/%d\n",
        sum(lt_outl), sum(d_outl), sum(lt_outl .== d_outl), n_genes)

# overall verdict on the final dispersion
mask = (d_final .>= 1e-6) .& (res.α_final .>= 1e-6)
within = abs.(log.(res.α_final[mask]) .- log.(d_final[mask])) .< 0.05  # within ~5%
@printf("\n[VERDICT] %.1f%% of genes agree on final dispersion within 5%% (|Δlog|<0.05)\n",
        100 * sum(within) / sum(mask))
