#!/usr/bin/env julia
# NMF on stacked 173+183 |log2 FC| matrix to separate CHARM from tox
# Columns: [173 doses 1..6 | 183 doses 1..6] = 12 columns
# CHARM genes change in 173 but not 183; tox genes change in both

using Printf
using Statistics: mean, quantile
using Random: MersenneTwister
using CSV, DataFrames
using CairoMakie

# Load R exports
nc_173 = Matrix(CSV.read(joinpath(@__DIR__, "export_nc_173.csv"), DataFrame)[:, 2:end])
nc_183 = Matrix(CSV.read(joinpath(@__DIR__, "export_nc_183.csv"), DataFrame)[:, 2:end])
moi_173 = Float64.(CSV.read(joinpath(@__DIR__, "export_meta_173.csv"), DataFrame).MOI)
moi_183 = Float64.(CSV.read(joinpath(@__DIR__, "export_meta_183.csv"), DataFrame).MOI)
gene_names_r = String.(CSV.read(joinpath(@__DIR__, "export_gene_meta.csv"), DataFrame).gene_name)

unique_doses = sort(unique(moi_173))
n_d = length(unique_doses)
dg_173 = [findall(moi_173 .== d) for d in unique_doses]
dg_183 = [findall(moi_183 .== d) for d in unique_doses]
n_genes = size(nc_173, 1)

# Dose-level means
dm_173 = zeros(n_genes, n_d)
dm_183 = zeros(n_genes, n_d)
for di in 1:n_d
    dm_173[:, di] = vec(mean(nc_173[:, dg_173[di]], dims=2))
    dm_183[:, di] = vec(mean(nc_183[:, dg_183[di]], dims=2))
end

# Filter: basemean >= 20 across all samples, dose-responsive in either construct
basemean = vec(mean(hcat(dm_173, dm_183), dims=2))

sig_idx = findall(1:n_genes) do gi
    basemean[gi] < 20.0 && return false
    gn = gene_names_r[gi]
    (gn == "" || gn == "NA" || ismissing(gn)) && return false
    b173 = max(dm_173[gi, 1], 0.5)
    b183 = max(dm_183[gi, 1], 0.5)
    any(abs(log2(max(dm_173[gi, di], 0.5) / b173)) > 0.5 for di in 2:n_d) ||
    any(abs(log2(max(dm_183[gi, di], 0.5) / b183)) > 0.5 for di in 2:n_d)
end
@printf("Dose-responsive genes: %d\n", length(sig_idx))

# Stacked |log2 FC| matrix: [173_doses | 183_doses]
n_g = length(sig_idx)
fc = zeros(n_g, 2 * n_d)
for (row, gi) in enumerate(sig_idx)
    b173 = max(dm_173[gi, 1], 0.5)
    b183 = max(dm_183[gi, 1], 0.5)
    for di in 1:n_d
        fc[row, di]      = abs(log2(max(dm_173[gi, di], 0.5) / b173))
        fc[row, n_d + di] = abs(log2(max(dm_183[gi, di], 0.5) / b183))
    end
end

# ══════════════════════════════════════════════════════════════════════════════
# NMF (K=4, matrix-form multiplicative updates)
# ══════════════════════════════════════════════════════════════════════════════

K = 4
rng = MersenneTwister(42)
W = abs.(randn(rng, n_g, K))
H = abs.(randn(rng, K, 2 * n_d))

for _ in 1:1000
    WtX = W' * fc
    WtWH = W' * (W * H)
    H .*= WtX ./ max.(WtWH, 1e-10)

    XHt = fc * H'
    WHHt = W * (H * H')
    W .*= XHt ./ max.(WHHt, 1e-10)
end

# No normalization — keep raw magnitudes

# ══════════════════════════════════════════════════════════════════════════════
# Identify and label factors
# ══════════════════════════════════════════════════════════════════════════════

println("\n══ H matrix (factors × [173 doses | 183 doses]) ══")
dose_labels = ["0", "0.5k", "2k", "8k", "32k", "128k"]
@printf("%-10s", "Factor")
for prefix in ["173", "183"]
    for dl in dose_labels
        @printf(" %s_%s", prefix, dl)
    end
end
println()
for k in 1:K
    @printf("%-10s", "F$k")
    for d in 1:(2*n_d)
        @printf(" %6.3f", H[k, d])
    end
    println()
end

# Score each factor: CHARM = high 173, low 183; Tox = high in both
h173 = H[:, 1:n_d]
h183 = H[:, n_d+1:end]
for k in 1:K
    ratio_173 = mean(h173[k, 2:end])
    ratio_183 = mean(h183[k, 2:end])
    specificity = ratio_173 / max(ratio_173 + ratio_183, 1e-10)
    peak_173 = argmax(h173[k, :])
    peak_183 = argmax(h183[k, :])
    @printf("  F%d: mean_173=%.3f mean_183=%.3f specificity_173=%.2f peak_173=%s peak_183=%s\n",
            k, ratio_173, ratio_183, specificity, dose_labels[peak_173], dose_labels[peak_183])
end

# Top 5 genes per factor
println()
for k in 1:K
    order = sortperm(W[:, k], rev=true)
    @printf("Top 5 for F%d:\n", k)
    for i in 1:min(5, n_g)
        g = order[i]
        gi = sig_idx[g]
        @printf("  %-15s w=%.3f  LFC128k: 173=%.2f, 183=%.2f\n",
                gene_names_r[gi], W[g, k],
                log2(max(dm_173[gi, end], 0.5) / max(dm_173[gi, 1], 0.5)),
                log2(max(dm_183[gi, end], 0.5) / max(dm_183[gi, 1], 0.5)))
    end
end

# ══════════════════════════════════════════════════════════════════════════════
# Sort genes by dominant factor for W heatmap
# ══════════════════════════════════════════════════════════════════════════════

dominant_factor = [argmax(W[g, :]) for g in 1:n_g]
gene_order = sortperm(1:n_g, by=g -> (dominant_factor[g], -W[g, dominant_factor[g]]))
W_sorted = W[gene_order, :]

# ══════════════════════════════════════════════════════════════════════════════
# Identify the 3 real factors (drop noise) by 173-specificity
# ══════════════════════════════════════════════════════════════════════════════

h173 = H[:, 1:n_d]
h183 = H[:, n_d+1:end]
spec_173 = [mean(h173[k, 2:end]) / max(mean(h173[k, 2:end]) + mean(h183[k, 2:end]), 1e-10) for k in 1:K]

# Build 3 simplex axes: F4 (CHARM), F2 (Early), F1+F3 (183-associated, merged)
# Identify by 173-specificity: highest = F4, mid = F2, two lowest = merge
spec_order = sortperm(spec_173, rev=true)
charm_k = spec_order[1]   # highest 173 specificity
early_k = spec_order[2]   # second highest
merge_ks = spec_order[3:4] # two lowest = 183-associated, merge them

simplex_labels = ["F$(charm_k)", "F$(early_k)", "F$(merge_ks[1])+F$(merge_ks[2])"]
@printf("\nSimplex axes: %s\n", join(simplex_labels, ", "))

# Build W3: 3 columns = [charm, early, merged]
W3 = hcat(W[:, charm_k], W[:, early_k], W[:, merge_ks[1]] .+ W[:, merge_ks[2]])
total_w = vec(sum(W3, dims=2))

# Exclude genes with negligible signal on all 3 real factors
valid = total_w .> 0.1
W3 = W3[valid, :]
total_w = total_w[valid]
sig_idx_valid = sig_idx[valid]
n_g_valid = sum(valid)
@printf("Genes in simplex: %d (excluded %d with near-zero loading)\n", n_g_valid, n_g - n_g_valid)

# Softmax normalization (temperature controls sharpness)
temperature = 0.5
W3_prop = copy(W3)
for g in 1:n_g_valid
    e = exp.(W3[g, :] ./ temperature)
    W3_prop[g, :] = e ./ sum(e)
end

# Ternary → Cartesian: vertices at (0,0), (1,0), (0.5, √3/2)
# Point = p1*v1 + p2*v2 + p3*v3
v1 = [0.0, 0.0]
v2 = [1.0, 0.0]
v3 = [0.5, sqrt(3)/2]

tx = W3_prop[:, 1] .* v1[1] .+ W3_prop[:, 2] .* v2[1] .+ W3_prop[:, 3] .* v3[1]
ty = W3_prop[:, 1] .* v1[2] .+ W3_prop[:, 2] .* v2[2] .+ W3_prop[:, 3] .* v3[2]

# Point size = total loading magnitude
sizes = clamp.(total_w ./ maximum(total_w) .* 25, 4, 30)

# Color by dominant factor
dom = [argmax(W3_prop[g, :]) for g in 1:n_g_valid]
factor_colors = [:cornflowerblue, :tomato, :gray60]  # CHARM, Early, Tox
colors = [factor_colors[d] for d in dom]

# ══════════════════════════════════════════════════════════════════════════════
# Plot: H heatmap + ternary simplex
# ══════════════════════════════════════════════════════════════════════════════

# Size/font conventions: 1 CSS px = 1 Makie unit
inch = 96
pt = 4/3
fig = Figure(size=(14inch, 5inch), fontsize=12pt)

h_crange = (0, maximum(H))

# ══════════════════════════════════════════════════════════════════════════════
# Panel A: NMF diagram (cartoon)
# ══════════════════════════════════════════════════════════════════════════════

ax_dia = Axis(fig[1:3, 1],
    topspinevisible=false, rightspinevisible=false,
    bottomspinevisible=false, leftspinevisible=false)
hidexdecorations!(ax_dia)
hideydecorations!(ax_dia)

# Draw X ≈ W × H schematic with colored rectangles
# X matrix (genes × doses)
x_left = 0.0; x_w = 2.0; x_h = 3.0; x_bot = 0.0
poly!(ax_dia, Rect(x_left, x_bot, x_w, x_h), color=(:teal, 0.2), strokewidth=1.5, strokecolor=:black)
text!(ax_dia, x_left + x_w/2, x_bot + x_h/2, text="X", fontsize=16pt,
      align=(:center, :center), font=:bold)
text!(ax_dia, x_left + x_w/2, x_bot + x_h + 0.15, text="genes × doses",
      fontsize=8pt, align=(:center, :bottom), color=:gray40)

# ≈ sign
text!(ax_dia, x_left + x_w + 0.3, x_bot + x_h/2, text="≈", fontsize=16pt,
      align=(:center, :center))

# W matrix (genes × K)
w_left = x_left + x_w + 0.6; w_w = 0.8; w_h = x_h
poly!(ax_dia, Rect(w_left, x_bot, w_w, w_h), color=(:cornflowerblue, 0.3), strokewidth=1.5, strokecolor=:black)
text!(ax_dia, w_left + w_w/2, x_bot + w_h/2, text="W", fontsize=16pt,
      align=(:center, :center), font=:bold)
text!(ax_dia, w_left + w_w/2, x_bot + w_h + 0.15, text="genes × K",
      fontsize=8pt, align=(:center, :bottom), color=:gray40)

# × sign
text!(ax_dia, w_left + w_w + 0.2, x_bot + x_h/2, text="×", fontsize=14pt,
      align=(:center, :center))

# H matrix (K × doses)
h_left = w_left + w_w + 0.4; h_w = x_w; h_h = 0.8
h_bot = x_bot + (x_h - h_h) / 2
poly!(ax_dia, Rect(h_left, h_bot, h_w, h_h), color=(:tomato, 0.3), strokewidth=1.5, strokecolor=:black)
text!(ax_dia, h_left + h_w/2, h_bot + h_h/2, text="H", fontsize=16pt,
      align=(:center, :center), font=:bold)
text!(ax_dia, h_left + h_w/2, h_bot + h_h + 0.15, text="K × doses",
      fontsize=8pt, align=(:center, :bottom), color=:gray40)

# Annotations below
text!(ax_dia, x_left + x_w/2, x_bot - 0.3, text="|log₂ FC|",
      fontsize=9pt, align=(:center, :top), color=:gray30)
text!(ax_dia, w_left + w_w/2, x_bot - 0.3, text="gene\nloadings",
      fontsize=9pt, align=(:center, :top), color=:gray30)
text!(ax_dia, h_left + h_w/2, x_bot - 0.3, text="dose\nprofiles",
      fontsize=9pt, align=(:center, :top), color=:gray30)

limits!(ax_dia, -0.5, 6.5, -1.2, 3.8)

# ══════════════════════════════════════════════════════════════════════════════
# Panel B: Two stacked H heatmaps
# ══════════════════════════════════════════════════════════════════════════════

# 183 (AAV) on top
ax_h1 = Axis(fig[1, 2],
    title="AAV",
    ylabel="Factor",
    yticks=(1:K, ["F$k" for k in 1:K]),
    xticks=(1:n_d, dose_labels),
    topspinevisible=false, rightspinevisible=false,
    yreversed=true,
    xticklabelsvisible=false, xlabelvisible=false,
    )

H_183 = H[:, n_d+1:end]
hm1 = heatmap!(ax_h1, 1:n_d, 1:K, H_183', colormap=:viridis, colorrange=h_crange)

# 173 (AAV + PRNP-CHARM) below
ax_h2 = Axis(fig[2, 2],
    title="AAV + PRNP-CHARM",
    xlabel="MOI", ylabel="Factor",
    yticks=(1:K, ["F$k" for k in 1:K]),
    xticks=(1:n_d, dose_labels),
    topspinevisible=false, rightspinevisible=false,
    yreversed=true,
    )

H_173 = H[:, 1:n_d]
heatmap!(ax_h2, 1:n_d, 1:K, H_173', colormap=:viridis, colorrange=h_crange)

rowsize!(fig.layout, 1, Auto(1))
rowsize!(fig.layout, 2, Auto(1))

# Colorbar vertical to the right of heatmaps (thin, spanning both)
Colorbar(fig[1:2, 3], hm1, label="Dose Effect Intensity", labelsize=9pt, ticklabelsize=7pt,
         width=8)

# ══════════════════════════════════════════════════════════════════════════════
# Panel C: Ternary simplex
# ══════════════════════════════════════════════════════════════════════════════

ax_t = Axis(fig[1:3, 4], aspect=1,
    topspinevisible=false, rightspinevisible=false,
    bottomspinevisible=false, leftspinevisible=false)
hidexdecorations!(ax_t)
hideydecorations!(ax_t)

# Triangle outline (black)
tri_x = [v1[1], v2[1], v3[1], v1[1]]
tri_y = [v1[2], v2[2], v3[2], v1[2]]
lines!(ax_t, tri_x, tri_y, color=:black, linewidth=2.5)

# Grid lines (0.25, 0.5, 0.75)
for frac in [0.25, 0.5, 0.75]
    for (va, vb, vc) in [(v1, v2, v3), (v2, v3, v1), (v3, v1, v2)]
        p1 = va .* frac .+ vb .* (1 - frac)
        p2 = va .* frac .+ vc .* (1 - frac)
        lines!(ax_t, [p1[1], p2[1]], [p1[2], p2[2]], color=:gray90, linewidth=0.5)
    end
end

# Points (small first, big on top)
order = sortperm(total_w)
scatter!(ax_t, tx[order], ty[order],
         color=colors[order], markersize=sizes[order], alpha=0.6)

# PRNP annotation with arrow (positioned inside triangle)
prnp_g = findfirst(i -> gene_names_r[sig_idx_valid[i]] == "PRNP", 1:n_g_valid)
if !isnothing(prnp_g)
    annotation!(ax_t, 0.15, 0.35, tx[prnp_g], ty[prnp_g],
        text="PRNP", fontsize=11pt, textcolor=:black,
        path=Ann.Paths.Arc(0.15),
        style=Ann.Styles.LineArrow(),
        labelspace=:data)
end

# Vertex labels
text!(ax_t, v1[1], v1[2], text=simplex_labels[1], fontsize=14pt, color=factor_colors[1],
      align=(:center, :top), offset=(0, -12), font=:bold)
text!(ax_t, v2[1], v2[2], text=simplex_labels[2], fontsize=14pt, color=factor_colors[2],
      align=(:center, :top), offset=(0, -12), font=:bold)
text!(ax_t, v3[1], v3[2], text=simplex_labels[3], fontsize=14pt, color=factor_colors[3],
      align=(:center, :bottom), offset=(0, 12), font=:bold)

limits!(ax_t, -0.12, 1.12, -0.18, 1.05)

# ══════════════════════════════════════════════════════════════════════════════
# Layout
# ══════════════════════════════════════════════════════════════════════════════

rowgap!(fig.layout, 8)
colgap!(fig.layout, 10)
colsize!(fig.layout, 1, Relative(0.22))
colsize!(fig.layout, 3, Fixed(20))

# Panel labels
Label(fig[1, 1, TopLeft()], "A", fontsize=16pt, font=:bold, padding=(0, 0, 0, 0))
Label(fig[1, 2, TopLeft()], "B", fontsize=16pt, font=:bold, padding=(0, 0, 0, 0))
Label(fig[1, 4, TopLeft()], "C", fontsize=16pt, font=:bold, padding=(0, 0, 0, 0))

save("benchmark/fig_nmf_heatmap.png", fig, px_per_unit=300/inch)
println("\nSaved: benchmark/fig_nmf_heatmap.png")
