#!/usr/bin/env julia
#
# Compare LongTails spike-and-slab vs DESeq2 Wald/LRT.
# Computes ROC-like metrics and prints a comparison table.
#
# Usage: julia --project=. benchmark/compare.jl
#

using DelimitedFiles
using Printf

const OUTDIR = joinpath(@__DIR__, "results")

# =============================================================================
# Load results
# =============================================================================

# LongTails
lt_lines = readlines(joinpath(OUTDIR, "longtails_results.csv"))
lt_genes = String[]
lt_pips = Float64[]       # with true dispersions
lt_pips_est = Float64[]   # with estimated dispersions
lt_labels = Bool[]
for line in lt_lines[2:end]
    parts = split(line, ',')
    push!(lt_genes, parts[1])
    push!(lt_pips, parse(Float64, parts[2]))
    push!(lt_pips_est, parse(Float64, parts[3]))
    push!(lt_labels, parse(Int, parts[4]) == 1)
end

# DESeq2
deseq_lines = readlines(joinpath(OUTDIR, "deseq2_results.csv"))
header = split(deseq_lines[1], ',')

# Parse into columns
n_genes = length(deseq_lines) - 1
deseq = Dict{String, Vector{Float64}}()
for col in header[2:end]
    deseq[strip(col, '"')] = fill(NaN, n_genes)
end

for (i, line) in enumerate(deseq_lines[2:end])
    parts = split(line, ',')
    for (ci, col) in enumerate(header[2:end])
        col_clean = strip(col, '"')
        val = parts[ci + 1]
        deseq[col_clean][i] = val == "NA" ? NaN : parse(Float64, val)
    end
end

n_ot = sum(lt_labels)
n_bg = length(lt_labels) - n_ot

println("="^70)
println("COMPARISON: LongTails spike-and-slab vs DESeq2")
println("  $n_ot off-targets, $n_bg background genes")
println("="^70)

# =============================================================================
# Compute sensitivity at fixed FPR thresholds
# =============================================================================

function sens_at_fpr(scores::Vector{Float64}, labels::Vector{Bool}, fpr_thresh::Float64;
                     higher_is_sig::Bool=true)
    n = length(scores)
    valid = .!isnan.(scores)
    idx = findall(valid)
    s = scores[idx]
    l = labels[idx]

    if higher_is_sig
        order = sortperm(s, rev=true)
    else
        order = sortperm(s)  # lower p-value = more significant
    end

    n_pos = sum(l)
    n_neg = length(l) - n_pos
    n_neg == 0 && return (0.0, 0)

    best_sens = 0.0
    best_tp = 0
    tp = 0; fp = 0
    for i in order
        if l[i]
            tp += 1
        else
            fp += 1
        end
        fpr = fp / n_neg
        if fpr <= fpr_thresh
            if tp / n_pos > best_sens
                best_sens = tp / n_pos
                best_tp = tp
            end
        else
            break
        end
    end
    return (best_sens, best_tp)
end

# =============================================================================
# Results table
# =============================================================================

methods = [
    ("LT (true disp)",       lt_pips,                          true),
    ("LT (est disp)",        lt_pips_est,                      true),
    ("DESeq2 Cont. LRT",     deseq["pval_cont_lrt"],           false),
    ("DESeq2 Wald (max vs 0)", deseq["pval_wald"],             false),
    ("DESeq2 Cat. LRT",      deseq["pval_cat_lrt"],            false),
]

fpr_thresholds = [0.001, 0.005, 0.01, 0.05]

println()
@printf("%-25s", "Method")
for fpr in fpr_thresholds
    @printf("  FPR<%.1f%%", fpr * 100)
end
println()
println("-"^70)

for (name, scores, higher) in methods
    @printf("%-25s", name)
    for fpr in fpr_thresholds
        sens, tp = sens_at_fpr(scores, lt_labels, fpr; higher_is_sig=higher)
        @printf("  %4.0f%% (%d/%d)", sens * 100, tp, n_ot)
    end
    println()
end

# =============================================================================
# Also report at standard significance thresholds for DESeq2
# =============================================================================

println()
println("DESeq2 at standard padj thresholds:")
println("-"^70)
@printf("%-25s  padj<0.05  padj<0.01  padj<0.001\n", "Method")
println("-"^70)

for (name, padj_col) in [
    ("Cont. LRT",      "padj_cont_lrt"),
    ("Wald (max vs 0)", "padj_wald"),
    ("Cat. LRT",        "padj_cat_lrt"),
]
    padj = deseq[padj_col]
    @printf("%-25s", name)
    for thresh in [0.05, 0.01, 0.001]
        sig = .!isnan.(padj) .& (padj .< thresh)
        tp = sum(sig .& lt_labels)
        fp = sum(sig .& .!lt_labels)
        @printf("  %d/%d TP %d FP", tp, n_ot, fp)
    end
    println()
end

# =============================================================================
# LongTails at PIP thresholds
# =============================================================================

println()
println("LongTails at PIP thresholds:")
println("-"^70)
for thresh in [0.5, 0.3, 0.1, 0.05]
    sig = lt_pips .> thresh
    tp = sum(sig .& lt_labels)
    fp = sum(sig .& .!lt_labels)
    @printf("  PIP > %.2f: %d/%d TP, %d FP (FDR=%.1f%%)\n",
            thresh, tp, n_ot, fp, fp / max(tp + fp, 1) * 100)
end
