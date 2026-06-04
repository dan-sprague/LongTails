#!/usr/bin/env julia
#
# Simulate dose-response data with known off-targets, run LongTails spike-and-slab,
# export for DESeq2 comparison.
#
# Usage: julia --project=. benchmark/simulate_and_export.jl
#

using LongTails
using Random
using Printf
using DelimitedFiles

const OUTDIR = joinpath(@__DIR__, "results")
mkpath(OUTDIR)

# =============================================================================
# Simulation parameters
# =============================================================================

const RNG = MersenneTwister(42)
const DOSES_MOI = [0, 500, 2000, 8000, 32000, 128000]
const N_REPS = 6           # replicates per dose
const N_BG = 2000          # background genes
const N_OT = 10            # off-target genes (sigmoid dose-response)
const N_GENES = N_BG + N_OT

# Off-target sigmoid parameters
const OT_EC50_LOG = log2(8000 + 1)    # ≈ 12.97
const OT_HILL = 1.0
const OT_EMAX_RANGE = (-1.0, -0.4)    # 40-100% knockdown (log-scale)

# =============================================================================
# Build design
# =============================================================================

dose_vec = Float64[]
for d in DOSES_MOI, _ in 1:N_REPS
    push!(dose_vec, Float64(d))
end
n_samples = length(dose_vec)
log_doses = log2.(dose_vec .+ 1.0)

println("Samples: $n_samples ($(length(DOSES_MOI)) doses × $N_REPS reps)")
println("Genes: $N_GENES ($N_OT off-targets + $N_BG background)")

# =============================================================================
# Simulate counts
# =============================================================================

# Size factors
sf_true = exp.(randn(RNG, n_samples) .* 0.1)
sf_true ./= exp(sum(log, sf_true) / n_samples)

K = zeros(Int, n_samples, N_GENES)
gene_names = String[]
true_labels = falses(N_GENES)  # true = off-target
true_emax = zeros(N_GENES)
true_dispersions = zeros(N_GENES)

for j in 1:N_GENES
    basemean = 10.0^(1.0 + 2.0 * rand(RNG))  # 10 to 1000
    α = 0.05 + 1.0 / basemean                  # dispersion trend
    α *= exp(randn(RNG) * 0.2)                  # noise around trend
    true_dispersions[j] = α

    is_ot = j <= N_OT
    if is_ot
        push!(gene_names, "OT_$j")
        true_labels[j] = true
        emax = OT_EMAX_RANGE[1] + rand(RNG) * (OT_EMAX_RANGE[2] - OT_EMAX_RANGE[1])
        true_emax[j] = emax
    else
        push!(gene_names, "BG_$(j - N_OT)")
    end

    for i in 1:n_samples
        μ = basemean * sf_true[i]

        if is_ot
            frac = 1.0 / (1.0 + exp(-OT_HILL * (log_doses[i] - OT_EC50_LOG)))
            μ *= exp(true_emax[j] * frac)
        end

        K[i, j] = LongTails.rand_negbin(RNG, max(μ, 0.1), α)
    end
end

# =============================================================================
# Run LongTails spike-and-slab
# =============================================================================

println("\n--- LongTails spike-and-slab ---")

model = @doseresponse begin
    @dag begin
        Dose → Response → Genes
    end
    @conditions begin
    end
    dose = :MOI
    dose_transform = x -> log2(x + 1)
end

design = (MOI = dose_vec,)

# Run with known dispersions (fair comparison — DESeq2 also estimates its own)
# and with estimated dispersions
println("\n--- With true dispersions ---")
result = LongTails.fit(model, Float64.(K), design;
                       gene_names=gene_names, n_em=5, n_lbfgs=50, min_count=5.0,
                       dispersions=true_dispersions, size_factors=sf_true)

println("\n--- With estimated dispersions ---")
result_est = LongTails.fit(model, Float64.(K), design;
                           gene_names=gene_names, n_em=5, n_lbfgs=50, min_count=5.0)

# =============================================================================
# Report LongTails results
# =============================================================================

pips = result.pips
order = sortperm(pips, rev=true)

println("\nTop 20 genes by PIP:")
println("-"^60)
@printf("%-6s %-12s %8s %5s\n", "Rank", "Gene", "PIP", "True")
println("-"^60)
for (rank, idx) in enumerate(order[1:min(20, N_GENES)])
    is_tp = true_labels[idx] ? "***" : ""
    @printf("%-6d %-12s %8.4f %5s\n", rank, gene_names[idx], pips[idx], is_tp)
end

# Sensitivity at various thresholds
println("\nSensitivity/Specificity:")
for thresh in [0.5, 0.3, 0.1, 0.05]
    tp = count(j -> true_labels[j] && pips[j] > thresh, 1:N_GENES)
    fp = count(j -> !true_labels[j] && pips[j] > thresh, 1:N_GENES)
    sens = tp / N_OT
    spec = 1.0 - fp / N_BG
    @printf("  PIP > %.2f: sens=%.2f spec=%.4f (TP=%d FP=%d)\n", thresh, sens, spec, tp, fp)
end

# =============================================================================
# Export for DESeq2
# =============================================================================

# Count matrix (genes × samples for DESeq2 convention)
counts_file = joinpath(OUTDIR, "counts.csv")
open(counts_file, "w") do io
    # Header
    sample_names = ["S$(i)" for i in 1:n_samples]
    println(io, "gene,", join(sample_names, ","))
    for j in 1:N_GENES
        print(io, gene_names[j])
        for i in 1:n_samples
            print(io, ",", K[i, j])
        end
        println(io)
    end
end

# Design table
design_file = joinpath(OUTDIR, "design.csv")
open(design_file, "w") do io
    println(io, "sample,MOI,log_dose")
    for i in 1:n_samples
        @printf(io, "S%d,%d,%.6f\n", i, Int(dose_vec[i]), log_doses[i])
    end
end

# True labels
labels_file = joinpath(OUTDIR, "true_labels.csv")
open(labels_file, "w") do io
    println(io, "gene,is_offtarget,true_emax")
    for j in 1:N_GENES
        @printf(io, "%s,%d,%.4f\n", gene_names[j], true_labels[j] ? 1 : 0, true_emax[j])
    end
end

# LongTails results (true dispersions)
lt_file = joinpath(OUTDIR, "longtails_results.csv")
open(lt_file, "w") do io
    println(io, "gene,pip,pip_est,is_offtarget")
    pips_est = result_est.pips
    for j in 1:N_GENES
        @printf(io, "%s,%.6f,%.6f,%d\n", gene_names[j], pips[j], pips_est[j],
                true_labels[j] ? 1 : 0)
    end
end

# LongTails estimated dispersions
disp_file = joinpath(OUTDIR, "longtails_dispersions.csv")
open(disp_file, "w") do io
    println(io, "gene,true_alpha,est_alpha,baseMean")
    for j in 1:N_GENES
        @printf(io, "%s,%.6f,%.6f,%.2f\n",
                gene_names[j], true_dispersions[j],
                result_est.dispersions[j], result_est.base_means[j])
    end
end

println("\nExported to $OUTDIR:")
println("  counts.csv ($(N_GENES) genes × $(n_samples) samples)")
println("  design.csv")
println("  true_labels.csv")
println("  longtails_results.csv")
println("\nRun: Rscript benchmark/run_deseq2.R")
