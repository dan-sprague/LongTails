#!/usr/bin/env julia
#
# Simulation matching the U19 CHARM experiment:
#   - 10 CHARM off-targets: Hill≈0.8, EC50≈6000, all downregulated
#   - 500 AAV toxicity genes: Hill≈2.5, EC50≈32000, up AND down
#   - 2000 background (null)
#
# The model does NOT know about directionality or two clusters.
# It fits a single spike-and-slab sigmoid — can it still find CHARM?
#
# Usage: julia --project=. benchmark/simulate_charm_tox.jl
#

using LongTails
using Random
using Printf
using DelimitedFiles

const OUTDIR = joinpath(@__DIR__, "results_charm")
mkpath(OUTDIR)

# =============================================================================
# Simulation parameters
# =============================================================================

const RNG = MersenneTwister(2024)
const DOSES_MOI = [0, 500, 2000, 8000, 32000, 128000]
const N_REPS = 6
const N_CHARM = 10
const N_TOX = 500
const N_BG = 2000
const N_GENES = N_CHARM + N_TOX + N_BG

# CHARM: low EC50, Hill < 1 (single-site binding), always down
const CHARM_EC50_LOG = log2(6000 + 1)     # ≈ 12.55
const CHARM_HILL_MEAN = 0.8
const CHARM_HILL_SD = 0.1
const CHARM_EMAX_RANGE = (-1.2, -0.4)     # 40-100% knockdown

# AAV toxicity: high EC50, steep Hill, up AND down
const TOX_EC50_LOG = log2(32000 + 1)       # ≈ 14.97
const TOX_HILL_MEAN = 2.5
const TOX_HILL_SD = 0.3
const TOX_EMAX_RANGE = (-1.5, 1.5)        # bidirectional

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
println("Genes: $N_GENES ($N_CHARM CHARM + $N_TOX toxicity + $N_BG background)")
println("CHARM: EC50≈6000, Hill≈0.8, Emax=-1.2 to -0.4 (down only)")
println("Tox:   EC50≈32000, Hill≈2.5, Emax=-1.5 to +1.5 (bidirectional)")

# =============================================================================
# Simulate
# =============================================================================

sf_true = exp.(randn(RNG, n_samples) .* 0.1)
sf_true ./= exp(sum(log, sf_true) / n_samples)

K = zeros(Int, n_samples, N_GENES)
gene_names = String[]
gene_class = Symbol[]  # :charm, :tox, :bg
true_emax = zeros(N_GENES)
true_ec50 = zeros(N_GENES)
true_hill = zeros(N_GENES)

for j in 1:N_GENES
    basemean = 10.0^(1.0 + 2.0 * rand(RNG))
    α = 0.05 + 1.0 / basemean
    α *= exp(randn(RNG) * 0.2)

    if j <= N_CHARM
        push!(gene_names, "CHARM_$j")
        push!(gene_class, :charm)
        true_emax[j] = CHARM_EMAX_RANGE[1] + rand(RNG) * (CHARM_EMAX_RANGE[2] - CHARM_EMAX_RANGE[1])
        true_ec50[j] = CHARM_EC50_LOG + randn(RNG) * 0.3
        true_hill[j] = max(CHARM_HILL_MEAN + randn(RNG) * CHARM_HILL_SD, 0.3)
    elseif j <= N_CHARM + N_TOX
        push!(gene_names, "TOX_$(j - N_CHARM)")
        push!(gene_class, :tox)
        true_emax[j] = TOX_EMAX_RANGE[1] + rand(RNG) * (TOX_EMAX_RANGE[2] - TOX_EMAX_RANGE[1])
        true_ec50[j] = TOX_EC50_LOG + randn(RNG) * 0.5
        true_hill[j] = max(TOX_HILL_MEAN + randn(RNG) * TOX_HILL_SD, 0.5)
    else
        push!(gene_names, "BG_$(j - N_CHARM - N_TOX)")
        push!(gene_class, :bg)
    end

    for i in 1:n_samples
        μ = basemean * sf_true[i]

        if gene_class[j] != :bg
            frac = 1.0 / (1.0 + exp(-true_hill[j] * (log_doses[i] - true_ec50[j])))
            μ *= exp(true_emax[j] * frac)
        end

        K[i, j] = LongTails.rand_negbin(RNG, max(μ, 0.1), α)
    end
end

# =============================================================================
# Run LongTails — single spike-and-slab (no knowledge of two clusters)
# =============================================================================

println("\n--- LongTails spike-and-slab (single component, no direction info) ---")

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

result = LongTails.fit(model, Float64.(K), design;
                       gene_names=gene_names, n_em=5, n_lbfgs=50, min_count=5.0,
                       max_components=3)

# Total PIP = probability of being in ANY sigmoid component (not null)
pips = vec(sum(result.pips, dims=2))

# =============================================================================
# Report
# =============================================================================

order = sortperm(pips, rev=true)

println("\nTop 30 genes by PIP:")
println("-"^70)
@printf("%-6s %-14s %6s %8s %8s %6s\n", "Rank", "Gene", "Class", "PIP", "EC50", "Emax")
println("-"^70)
for (rank, idx) in enumerate(order[1:min(30, N_GENES)])
    cls = gene_class[idx]
    ec50_str = cls == :bg ? "-" : @sprintf("%.0f", 2^true_ec50[idx] - 1)
    emax_str = cls == :bg ? "-" : @sprintf("%.2f", true_emax[idx])
    @printf("%-6d %-14s %6s %8.4f %8s %6s\n", rank, gene_names[idx], cls, pips[idx], ec50_str, emax_str)
end

# Sensitivity by class
println("\n" * "="^60)
println("DETECTION BY CLASS")
println("="^60)

for (cls, n_cls) in [(:charm, N_CHARM), (:tox, N_TOX), (:bg, N_BG)]
    mask = gene_class .== cls
    cls_pips = pips[mask]
    for thresh in [0.5, 0.1, 0.01]
        n_det = count(>(thresh), cls_pips)
        @printf("  %-6s PIP > %.2f: %d / %d (%.0f%%)\n",
                cls, thresh, n_det, n_cls, 100 * n_det / n_cls)
    end
    println()
end

# Can we separate CHARM from TOX by fitted EC50?
println("="^60)
println("FITTED PARAMETERS (top 50 by PIP)")
println("="^60)
P = size(result.gene_params[1], 2) - 3  # baseline params
@printf("%-14s %6s %8s %8s %8s %8s %5s\n", "Gene", "Class", "PIP", "Fit.EC50", "Fit.Hill", "Fit.Emax", "Comp")
println("-"^60)
for (rank, idx) in enumerate(order[1:min(50, N_GENES)])
    pips[idx] > 0.001 || break
    cls = gene_class[idx]
    # Find which component this gene is most likely in
    best_k = argmax(result.pips[idx, :])
    z_ec50 = result.gene_params[best_k][idx, P + 2]
    z_hill = result.gene_params[best_k][idx, P + 3]
    emax = result.gene_params[best_k][idx, P + 1]
    h = result.hypers[best_k]
    fit_ec50 = 2^(h[1] + h[2] * z_ec50) - 1
    fit_hill = exp(h[3] + h[4] * z_hill)
    @printf("%-14s %6s %8.4f %8.0f %8.2f %8.3f %5d\n",
            gene_names[idx], cls, pips[idx], fit_ec50, fit_hill, emax, best_k)
end

println("\nHyperparameters:")
for k in 1:result.n_components
    h = result.hypers[k]
    ec50_moi = 2^h[1] - 1
    hill = exp(h[3])
    @printf("  Component %d: EC50=%.0f (log2: %.2f ± %.2f), Hill=%.2f (log: %.2f ± %.2f), π=%.5f\n",
            k, ec50_moi, h[1], h[2], hill, h[3], h[4], result.pi_estimates[k])
end

# Per-component detection
println("\nPer-component assignment (PIP > 0.5):")
for k in 1:result.n_components
    charm_in_k = count(j -> gene_class[j] == :charm && result.pips[j, k] > 0.5, 1:N_GENES)
    tox_in_k = count(j -> gene_class[j] == :tox && result.pips[j, k] > 0.5, 1:N_GENES)
    bg_in_k = count(j -> gene_class[j] == :bg && result.pips[j, k] > 0.5, 1:N_GENES)
    @printf("  Component %d: %d CHARM, %d TOX, %d BG\n", k, charm_in_k, tox_in_k, bg_in_k)
end

# =============================================================================
# Export
# =============================================================================

lt_file = joinpath(OUTDIR, "results.csv")
open(lt_file, "w") do io
    println(io, "gene,class,pip,true_emax,true_ec50,true_hill")
    for j in 1:N_GENES
        ec50_val = gene_class[j] == :bg ? 0.0 : 2^true_ec50[j] - 1
        @printf(io, "%s,%s,%.6f,%.4f,%.0f,%.2f\n",
                gene_names[j], gene_class[j], pips[j],
                true_emax[j], ec50_val, true_hill[j])
    end
end

# Also export counts for DESeq2
counts_file = joinpath(OUTDIR, "counts.csv")
open(counts_file, "w") do io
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

design_file = joinpath(OUTDIR, "design.csv")
open(design_file, "w") do io
    println(io, "sample,MOI,log_dose")
    for i in 1:n_samples
        @printf(io, "S%d,%d,%.6f\n", i, Int(dose_vec[i]), log_doses[i])
    end
end

labels_file = joinpath(OUTDIR, "true_labels.csv")
open(labels_file, "w") do io
    println(io, "gene,class,is_charm,is_tox,true_emax,true_ec50,true_hill")
    for j in 1:N_GENES
        ec50_val = gene_class[j] == :bg ? 0.0 : 2^true_ec50[j] - 1
        @printf(io, "%s,%s,%d,%d,%.4f,%.0f,%.2f\n",
                gene_names[j], gene_class[j],
                gene_class[j] == :charm ? 1 : 0,
                gene_class[j] == :tox ? 1 : 0,
                true_emax[j], ec50_val, true_hill[j])
    end
end

println("\nExported to $OUTDIR")
