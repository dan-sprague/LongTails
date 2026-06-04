#!/usr/bin/env julia
# Plot: CHARM dose-response sigmoids using DESeq2-normalized counts from R
#
# Layers:
#   1. Light grey — toxicity genes (PIP_tox >= 0.99)
#   2. Red (down) — CHARM knockdown off-targets (beta < 0, PIP_charm >= 0.99)
#   3. Orange (up) — CHARM upregulated off-targets (beta > 0, PIP_charm >= 0.99)
#   4. Blue — PRNP
#   5. Population mixture sigmoids for down + up classes

using Printf
using Statistics: mean
using CSV, DataFrames
using CairoMakie
using Optim
using SpecialFunctions: erfc
using ForwardDiff

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

# Run the mixture model to get PIPs and betas
include(joinpath(@__DIR__, "charm_mixture.jl"))

# ══════════════════════════════════════════════════════════════════════════════
# Load DESeq2-normalized counts exported from R
# ══════════════════════════════════════════════════════════════════════════════

nc_173_df = CSV.read(joinpath(@__DIR__, "export_nc_173.csv"), DataFrame)
nc_183_df = CSV.read(joinpath(@__DIR__, "export_nc_183.csv"), DataFrame)
meta_173  = CSV.read(joinpath(@__DIR__, "export_meta_173.csv"), DataFrame)
meta_183  = CSV.read(joinpath(@__DIR__, "export_meta_183.csv"), DataFrame)
gene_meta = CSV.read(joinpath(@__DIR__, "export_gene_meta.csv"), DataFrame)

# Build matrices: genes × samples → samples × genes (to match K_act layout)
nc_173 = Matrix(nc_173_df[:, 2:end])'  # n_samples_173 × n_genes
nc_183 = Matrix(nc_183_df[:, 2:end])'  # n_samples_183 × n_genes

moi_173 = Float64.(meta_173.MOI)
moi_183 = Float64.(meta_183.MOI)

gene_names_r = String.(gene_meta.gene_name)
gene_ids_r   = String.(gene_meta.gene_id)
n_genes_r = length(gene_names_r)

dose_groups_173 = [findall(moi_173 .== d) for d in unique_doses]
dose_groups_183 = [findall(moi_183 .== d) for d in unique_doses]

@printf("Loaded R exports: %d genes, %d act samples, %d ref samples\n",
        n_genes_r, size(nc_173, 1), size(nc_183, 1))

# ══════════════════════════════════════════════════════════════════════════════
# Reference-normalized dose profiles (using R's DESeq2 normalization)
# ══════════════════════════════════════════════════════════════════════════════

function ref_norm_profile_r(gene_idx)
    n_d = length(unique_doses)
    frac = zeros(n_d)
    baseline_act = max(mean(nc_173[i, gene_idx] for i in dose_groups_173[1]), 1.0)
    baseline_ref = max(mean(nc_183[i, gene_idx] for i in dose_groups_183[1]), 0.5)
    ratio = baseline_act / baseline_ref
    for di in 1:n_d
        act = mean(nc_173[i, gene_idx] for i in dose_groups_173[di])
        ref = max(mean(nc_183[i, gene_idx] for i in dose_groups_183[di]), 0.5)
        frac[di] = (act / ref) / ratio
    end
    frac
end

# 183-only dose profile (for tox genes — tox signal cancels in ref normalization)
function tox_profile_r(gene_idx)
    n_d = length(unique_doses)
    frac = zeros(n_d)
    baseline = max(mean(nc_183[i, gene_idx] for i in dose_groups_183[1]), 0.5)
    for di in 1:n_d
        val = mean(nc_183[i, gene_idx] for i in dose_groups_183[di])
        frac[di] = val / baseline
    end
    frac
end

# ══════════════════════════════════════════════════════════════════════════════
# NLS sigmoid fit via Optim Newton (TwiceDifferentiable + ForwardDiff)
# ══════════════════════════════════════════════════════════════════════════════

function fit_sigmoid_newton(logdoses, frac; start_emax=-0.5, start_logec50=13.0)
    n = length(logdoses)
    function sse(p)
        emax, logec50 = p
        s = 0.0
        @inbounds for i in 1:n
            sig = 1.0 / (1.0 + exp(-(logdoses[i] - logec50)))
            s += (frac[i] - (1.0 + emax * sig))^2
        end
        s
    end

    g!(G, p) = copyto!(G, ForwardDiff.gradient(sse, p))
    h!(H, p) = copyto!(H, ForwardDiff.hessian(sse, p))
    td = TwiceDifferentiable(sse, g!, h!, [start_emax, start_logec50])
    res = optimize(td, [start_emax, start_logec50], Newton(),
                   Optim.Options(iterations=500, g_tol=1e-10))
    p = Optim.minimizer(res)
    return p[1], p[2]
end

# ══════════════════════════════════════════════════════════════════════════════
# Map mixture model genes → R export gene indices
# ══════════════════════════════════════════════════════════════════════════════

# Build lookup: gene_name → index in R export
gene_name_to_ridx = Dict(gene_names_r[i] => i for i in 1:n_genes_r)

pip_threshold = 0.99
logdose_fine = range(logdoses[1], logdoses[end]; length=200)

# Storage
gene_points = NamedTuple[]
gene_curves = NamedTuple[]

function collect_genes!(indices, pip_vec, beta_vec, class::Symbol)
    for idx in indices
        gi = fi[idx]
        gname = gene_names[gi]
        ridx = get(gene_name_to_ridx, gname, nothing)
        isnothing(ridx) && continue

        β = beta_vec[idx]
        pip = pip_vec[idx]

        frac = class == :tox ? tox_profile_r(ridx) : ref_norm_profile_r(ridx)
        push!(gene_points, (name=gname, x=copy(logdoses), y=copy(frac),
                             class=class, beta=β, pip=pip))

        # Fit sigmoid
        try
            start_e = if β > 0
                maximum(frac) - 1.0
            else
                minimum(frac) - 1.0
            end
            mid_val = (1.0 + start_e / 2.0)
            mid_idx = argmin(abs.(frac .- mid_val))
            start_l = logdoses[mid_idx]
            emax, logec50 = fit_sigmoid_newton(logdoses, frac;
                start_emax=start_e, start_logec50=start_l)
            curve_y = [1.0 + emax / (1.0 + exp(-(ld - logec50))) for ld in logdose_fine]
            push!(gene_curves, (name=gname, x=collect(logdose_fine), y=curve_y,
                                 class=class, beta=β, pip=pip,
                                 ec50=2^logec50 - 1, emax=emax))
        catch e
            @warn "Sigmoid fit failed for $gname" exception=e
        end
    end
end

# CHARM hits (PIP_charm >= threshold)
charm_hits = findall(pip_charm .>= pip_threshold)
@printf("CHARM hits (PIP >= %.2f): %d\n", pip_threshold, length(charm_hits))

# Split into PRNP, knockdown (beta < 0), upregulated (beta > 0)
prnp_hits = filter(idx -> gene_names[fi[idx]] == "PRNP", charm_hits)
down_hits = filter(idx -> gene_names[fi[idx]] != "PRNP" && beta_charm[idx] < 0, charm_hits)
up_hits   = filter(idx -> gene_names[fi[idx]] != "PRNP" && beta_charm[idx] > 0, charm_hits)

# Toxicity hits (PIP_tox >= threshold, excluding CHARM-classified)
charm_set = Set(fi[idx] for idx in charm_hits)
tox_hits  = filter(idx -> pip_tox[idx] >= pip_threshold && !(fi[idx] in charm_set), 1:length(pip_tox))

@printf("  PRNP: %d, Down: %d, Up: %d, Tox: %d\n",
        length(prnp_hits), length(down_hits), length(up_hits), length(tox_hits))

collect_genes!(tox_hits, pip_tox, beta_tox, :tox)
collect_genes!(down_hits, pip_charm, beta_charm, :down)
collect_genes!(up_hits, pip_charm, beta_charm, :up)
collect_genes!(prnp_hits, pip_charm, beta_charm, :prnp)

@printf("Sigmoid fits: %d total\n", length(gene_curves))

# ══════════════════════════════════════════════════════════════════════════════
# Per-gene emax test (two-stage: summarize per gene, then test across genes)
# Uses ALL non-PRNP CHARM hits to avoid circularity with beta sign selection
# ══════════════════════════════════════════════════════════════════════════════

charm_emax = Float64[gc.emax for gc in gene_curves if gc.class in (:down, :up)]
n_charm_ot = length(charm_emax)

if n_charm_ot > 0
    # Wilcoxon signed-rank test (H0: median emax = 0)
    # Test statistic W+ = sum of ranks of positive values
    abs_emax = abs.(charm_emax)
    ranks = sortperm(sortperm(abs_emax))  # tied ranks (no ties expected)
    W_plus = sum(ranks[i] for i in 1:n_charm_ot if charm_emax[i] > 0; init=0.0)
    W_minus = sum(ranks[i] for i in 1:n_charm_ot if charm_emax[i] < 0; init=0.0)
    n_nonzero = count(!=(0.0), charm_emax)

    # Normal approximation for p-value
    E_W = n_nonzero * (n_nonzero + 1) / 4.0
    Var_W = n_nonzero * (n_nonzero + 1) * (2 * n_nonzero + 1) / 24.0
    z_wilcox = (W_plus - E_W) / sqrt(Var_W)

    # Also simple t-test on emax
    mean_emax = mean(charm_emax)
    std_emax = sqrt(sum((e - mean_emax)^2 for e in charm_emax) / (n_charm_ot - 1))
    t_stat = mean_emax / (std_emax / sqrt(n_charm_ot))

    # One-sided p-values (testing emax < 0)
    # Using normal approximation for both
    # For Wilcoxon: small W+ means values are predominantly negative
    p_wilcox = 0.5 * erfc(-z_wilcox / sqrt(2.0))  # P(Z <= z), want left tail
    p_ttest = 0.5 * erfc(-t_stat / sqrt(2.0))      # normal approx for t

    n_neg = count(<(0), charm_emax)
    n_pos = count(>(0), charm_emax)

    println("\n── Per-gene emax summary (all non-PRNP CHARM hits) ──")
    @printf("  n = %d genes (%d negative, %d positive emax)\n", n_charm_ot, n_neg, n_pos)
    @printf("  Mean emax: %.4f, SD: %.4f\n", mean_emax, std_emax)
    @printf("  Median emax: %.4f\n", (sort(charm_emax)[(n_charm_ot+1)÷2]))
    @printf("  t-test (H0: mean=0):    t=%.2f, p=%.2e (one-sided, emax<0)\n", t_stat, p_ttest)
    @printf("  Wilcoxon signed-rank:   W+=%.0f, W-=%.0f, z=%.2f, p=%.2e (one-sided)\n",
            W_plus, W_minus, z_wilcox, p_wilcox)
end

# ══════════════════════════════════════════════════════════════════════════════
# Population mixture sigmoids (PIP-weighted mean profiles)
# ══════════════════════════════════════════════════════════════════════════════

function fit_pop_sigmoid(hit_indices, pip_vec, beta_vec; label="", use_tox_profile=false)
    # Pool all gene dose-means as replicates, weighted by PIP * |beta|
    all_x = Float64[]
    all_y = Float64[]
    all_w = Float64[]
    for idx in hit_indices
        gi = fi[idx]
        gname = gene_names[gi]
        ridx = get(gene_name_to_ridx, gname, nothing)
        isnothing(ridx) && continue
        frac = use_tox_profile ? tox_profile_r(ridx) : ref_norm_profile_r(ridx)
        w = pip_vec[idx] * abs(beta_vec[idx])
        for di in 1:length(logdoses)
            push!(all_x, logdoses[di])
            push!(all_y, frac[di])
            push!(all_w, w)
        end
    end
    all_w ./= mean(all_w)  # normalize so SSE scale is reasonable

    n = length(all_x)
    function wsse(p)
        emax, logec50 = p
        s = 0.0
        @inbounds for i in 1:n
            sig = 1.0 / (1.0 + exp(-(all_x[i] - logec50)))
            s += all_w[i] * (all_y[i] - (1.0 + emax * sig))^2
        end
        s
    end

    # Starting values from weighted mean profile
    w_norm = all_w ./ sum(all_w)
    mean_last = sum(all_w[i] * all_y[i] for i in 1:n if all_x[i] == logdoses[end]) /
                sum(all_w[i] for i in 1:n if all_x[i] == logdoses[end])
    start_e = mean_last - 1.0

    g!(G, p) = copyto!(G, ForwardDiff.gradient(wsse, p))
    h!(H, p) = copyto!(H, ForwardDiff.hessian(wsse, p))
    td = TwiceDifferentiable(wsse, g!, h!, [start_e, 14.0])
    res = optimize(td, [start_e, 14.0], Newton(),
                   Optim.Options(iterations=500, g_tol=1e-10))
    p = Optim.minimizer(res)
    emax, logec50 = p

    curve = [1.0 + emax / (1.0 + exp(-(ld - logec50))) for ld in logdose_fine]
    @printf("Population %s: EC50=%.0f MOI, emax=%.3f (n=%d genes, %d points)\n",
            label, 2^logec50 - 1, emax, length(hit_indices), n)
    return curve
end

pop_down_curve = length(down_hits) > 0 ? fit_pop_sigmoid(down_hits, pip_charm, beta_charm; label="down") : nothing
pop_up_curve   = length(up_hits) > 0   ? fit_pop_sigmoid(up_hits, pip_charm, beta_charm; label="up") : nothing

# Tox population sigmoid: mean profile of upgoing tox genes, then fit
tox_up_hits = filter(idx -> beta_tox[idx] > 0, tox_hits)
pop_tox_curve = length(tox_up_hits) > 0 ? fit_pop_sigmoid(tox_up_hits, pip_tox, beta_tox; label="tox (up)", use_tox_profile=true) : nothing

# ══════════════════════════════════════════════════════════════════════════════
# Plot with CairoMakie
# ══════════════════════════════════════════════════════════════════════════════

prnp_beta = abs(beta_charm[findfirst(pip_charm .>= pip_threshold)])

fig = Figure(size=(800, 900), fontsize=18)
ax = Axis(fig[1, 1],
    xlabel="MOI",
    ylabel="Fraction of baseline expression",
    xticks=(logdoses[2:end], ["0.5k", "2k", "8k", "32k", "128k"]),
    topspinevisible=false,
    rightspinevisible=false)

xlims!(ax, log2(401), nothing)
ylims!(ax, 0, 2.0)

# Reference line
hlines!(ax, [1.0], color=:gray80, linestyle=:dash, linewidth=0.5)

# --- Layer 1: Tox genes (light grey) ---
for gc in gene_curves
    gc.class == :tox || continue
    lines!(ax, gc.x, gc.y, color=(:gray70, 0.25), linewidth=0.5)
end
for gp in gene_points
    gp.class == :tox || continue
    scatter!(ax, gp.x, gp.y, color=(:gray70, 0.25), markersize=3)
end
# Tox population sigmoid (thick dashed grey)
tox_entry = if !isnothing(pop_tox_curve)
    [LineElement(color=:gray50, linewidth=3, linestyle=:dash)]
else nothing end
if !isnothing(pop_tox_curve)
    lines!(ax, collect(logdose_fine), pop_tox_curve, color=:gray50, linewidth=3,
           linestyle=:dash)
end

# --- Layer 2: CHARM knockdown off-targets (tomato) ---
for gc in gene_curves
    gc.class == :down || continue
    lines!(ax, gc.x, gc.y, color=(:tomato, 0.25), linewidth=0.8)
end
for gp in gene_points
    gp.class == :down || continue
    scatter!(ax, gp.x, gp.y, color=(:tomato, 0.25), markersize=5)
end

# Population down mixture (solid thick tomato)
if !isnothing(pop_down_curve)
    lines!(ax, collect(logdose_fine), pop_down_curve, color=:tomato3, linewidth=3)
end

# --- Layer 3: CHARM upregulated off-targets (tomato, thin) ---
for gc in gene_curves
    gc.class == :up || continue
    lines!(ax, gc.x, gc.y, color=(:tomato, 0.25), linewidth=0.8)
end
for gp in gene_points
    gp.class == :up || continue
    scatter!(ax, gp.x, gp.y, color=(:tomato, 0.25), markersize=5)
end

# Population up mixture (dashed thick tomato)
if !isnothing(pop_up_curve)
    lines!(ax, collect(logdose_fine), pop_up_curve, color=:tomato3, linewidth=3,
           linestyle=:dash)
end

# --- Layer 4: PRNP (cornflowerblue, on top) ---
for gc in gene_curves
    gc.class == :prnp || continue
    lines!(ax, gc.x, gc.y, color=:cornflowerblue, linewidth=3)
end
for gp in gene_points
    gp.class == :prnp || continue
    scatter!(ax, gp.x, gp.y, color=:cornflowerblue, markersize=10)
end

# Legend below the plot
legend_entries = [
    [LineElement(color=:cornflowerblue, linewidth=3)],
    [LineElement(color=:tomato3, linewidth=3)],
    [LineElement(color=:tomato3, linewidth=3, linestyle=:dash)],
    [LineElement(color=:gray50, linewidth=3, linestyle=:dash)],
]
legend_labels = [
    "PRNP",
    "Down mixture (n=$(length(down_hits)))",
    "Up mixture (n=$(length(up_hits)))",
    "Tox mixture (n=$(length(tox_up_hits)))",
]
Legend(fig[2, 1], legend_entries, legend_labels,
    orientation=:horizontal, framevisible=false, labelsize=12,
    tellheight=true, tellwidth=false)

rowgap!(fig.layout, 5)

save("benchmark/fig_mixture_sigmoids.png", fig, px_per_unit=2)
println("Saved: benchmark/fig_mixture_sigmoids.png")
