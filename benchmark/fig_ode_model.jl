#!/usr/bin/env julia
# ODE model: PRNP as permissive factor for AAV-driven inflammation
#
# I* = constant cofactor (like FYN/STIP1/CAV1 — stable across doses)
# PrP × I* complex modulates inflammatory response to AAV stress
#
# State variables:
#   P = PRNP (stress-induced, CHARM-knocked-down)
#   F = Inflammatory genes (AAV-stress-driven, PrP×I*-modulated)
#   U = UPR (ER stress from PrP loss)
#
# Constants:
#   I* = cofactor level (fixed)
#   S(dose) = AAV stress (sigmoid input)
#   C(dose) = CHARM knockdown (sigmoid input, 173 only)

using OrdinaryDiffEq
using Optim
using CairoMakie
using CSV, DataFrames, Statistics, Printf

inch = 96; pt = 4/3

# ══════════════════════════════════════════════════════════════════════════════
# Load data
# ══════════════════════════════════════════════════════════════════════════════

nc_173 = Matrix(CSV.read(joinpath(@__DIR__, "export_nc_173.csv"), DataFrame)[:, 2:end])
nc_183 = Matrix(CSV.read(joinpath(@__DIR__, "export_nc_183.csv"), DataFrame)[:, 2:end])
moi_173 = Float64.(CSV.read(joinpath(@__DIR__, "export_meta_173.csv"), DataFrame).MOI)
moi_183 = Float64.(CSV.read(joinpath(@__DIR__, "export_meta_183.csv"), DataFrame).MOI)
gn = String.(CSV.read(joinpath(@__DIR__, "export_gene_meta.csv"), DataFrame).gene_name)

doses = [0.0, 500, 2000, 8000, 32000, 128000]
logdoses = log2.(doses .+ 1)
dose_labels = ["0", "0.5k", "2k", "8k", "32k", "128k"]
n_d = length(doses)
dg173 = [findall(moi_173 .== d) for d in doses]
dg183 = [findall(moi_183 .== d) for d in doses]

function get_profile(gene)
    gi = findfirst(==(gene), gn)
    isnothing(gi) && return nothing, nothing
    v173 = [mean(nc_173[gi, g]) for g in dg173]
    v183 = [mean(nc_183[gi, g]) for g in dg183]
    v173 ./ v173[1], v183 ./ v183[1]
end

fit_targets = [
    ("PRNP", :P), ("CXCL6", :F), ("IL1B", :F), ("C3", :F),
    ("CXCL1", :F),
]
data_173 = Dict(g => get_profile(g)[1] for (g, _) in fit_targets)
data_183 = Dict(g => get_profile(g)[2] for (g, _) in fit_targets)

# ══════════════════════════════════════════════════════════════════════════════
# ODE system
# ══════════════════════════════════════════════════════════════════════════════

# θ (9 params, log-transformed):
#  1: α_P     basal PRNP production
#  2: β_PS    stress → PRNP upregulation
#  3: δ_P     PRNP degradation
#  4: γ_C     CHARM knockdown rate
#  5: K_mod   half-max for PrP×I* gating
#  6: β_F     inflammatory response scale
#  7: δ_F     inflammatory turnover
#  8: s_ec50  stress sigmoid EC50 (log2 scale)
#  9: s_hill  stress sigmoid hill coefficient

charm_ec50 = log2(3103 + 1)

function build_model(θ)
    α_P, β_PS, δ_P, γ_C, K_mod = exp.(θ[1:5])
    β_F, δ_F = exp.(θ[6:7])
    s_ec50, s_hill = exp.(θ[8:9])

    S_of(ld) = 1.0 / (1.0 + exp(-(ld - s_ec50) * s_hill))
    C_of(ld) = 0.95 / (1.0 + exp(-(ld - charm_ec50)))

    P_base = α_P / δ_P

    function ode!(du, u, p, t)
        P, F = u
        S, C = p

        gate = P / (K_mod + P)

        # PRNP: basal + stress induction - degradation - CHARM knockdown
        du[1] = α_P + β_PS * S - δ_P * P - γ_C * C * P

        # Inflammatory: (basal + stress) × PrP×I* gate
        du[2] = β_F * (1.0 + S) * gate - δ_F * F
    end

    return ode!, S_of, C_of
end

function simulate(θ)
    ode!, S_of, C_of = build_model(θ)

    # Baseline
    u0_init = [1.0, 0.0]
    prob0 = ODEProblem(ode!, u0_init, (0.0, 300.0), [0.0, 0.0])
    sol0 = solve(prob0, Tsit5(), abstol=1e-10, reltol=1e-10, save_everystep=false)
    u0 = sol0.u[end]

    ss_173 = Vector{Vector{Float64}}(undef, n_d)
    ss_183 = Vector{Vector{Float64}}(undef, n_d)

    for di in 1:n_d
        S = S_of(logdoses[di]); C = C_of(logdoses[di])
        sol183 = solve(ODEProblem(ode!, copy(u0), (0.0, 300.0), [S, 0.0]),
                       Tsit5(), abstol=1e-10, reltol=1e-10, save_everystep=false)
        ss_183[di] = sol183.u[end]
        sol173 = solve(ODEProblem(ode!, copy(u0), (0.0, 300.0), [S, C]),
                       Tsit5(), abstol=1e-10, reltol=1e-10, save_everystep=false)
        ss_173[di] = sol173.u[end]
    end
    return ss_173, ss_183, u0
end

function loss(θ)
    ss_173, ss_183, u0 = try; simulate(θ); catch; return 1e6; end
    any(any(!isfinite, s) for s in ss_173) && return 1e6
    any(any(!isfinite, s) for s in ss_183) && return 1e6

    vi_map = Dict(:P => 1, :F => 2)
    sse = 0.0
    for (gene, var) in fit_targets
        vi = vi_map[var]
        u0[vi] < 1e-10 && return 1e6
        w = gene == "PRNP" ? 2.0 : 1.0
        for di in 1:n_d
            sse += w * (ss_173[di][vi] / u0[vi] - data_173[gene][di])^2
            sse += w * (ss_183[di][vi] / u0[vi] - data_183[gene][di])^2
        end
    end
    sse
end

# ══════════════════════════════════════════════════════════════════════════════
# Fit
# ══════════════════════════════════════════════════════════════════════════════

θ0 = [
    log(1.0),   # α_P
    log(0.5),   # β_PS
    log(1.0),   # δ_P
    log(5.0),   # γ_C
    log(0.3),   # K_mod
    log(1.0),   # β_F
    log(0.8),   # δ_F
    log(15.0),  # s_ec50
    log(1.5),   # s_hill
]

# Add penalty to loss to keep stress params reasonable
function loss_penalized(θ)
    l = loss(θ)
    # Penalize stress EC50 outside [12, 18] and hill outside [0.5, 5]
    s_ec50 = exp(θ[8]); s_hill = exp(θ[9])
    l += 100.0 * max(0, 12.0 - s_ec50)^2 + 100.0 * max(0, s_ec50 - 18.0)^2
    l += 100.0 * max(0, 0.5 - s_hill)^2 + 100.0 * max(0, s_hill - 5.0)^2
    l
end

@printf("Initial loss: %.4f\n", loss(θ0))
println("Fitting...")

global best_θ = copy(θ0)
global best_loss = loss_penalized(θ0)

using Random
Random.seed!(42)

for restart in 1:8
    θ_start = restart == 1 ? copy(θ0) : best_θ .+ 0.5 .* randn(length(θ0))

    result = optimize(loss_penalized, θ_start, NelderMead(),
        Optim.Options(iterations=30000))

    l = Optim.minimum(result)
    @printf("  Restart %d: loss=%.4f (%d iters)\n", restart, l, Optim.iterations(result))
    if l < best_loss
        global best_loss = l
        global best_θ = Optim.minimizer(result)
    end
end

θ_opt = best_θ
@printf("Best loss: %.4f\n", best_loss)

pnames = ["α_P", "β_PS", "δ_P", "γ_C", "K_mod",
          "β_F", "δ_F", "s_ec50", "s_hill"]
println("\nFitted parameters:")
for (n, v) in zip(pnames, exp.(θ_opt))
    @printf("  %-10s = %.4f\n", n, v)
end

# ══════════════════════════════════════════════════════════════════════════════
# Simulate fitted model
# ══════════════════════════════════════════════════════════════════════════════

ss_173, ss_183, u0 = simulate(θ_opt)
ode_fit!, S_fit, C_fit = build_model(θ_opt)

# Time evolution
prob0 = ODEProblem(ode_fit!, [1.0, 0.0], (0.0, 300.0), [0.0, 0.0])
u0_fit = solve(prob0, Tsit5(), abstol=1e-10, reltol=1e-10, save_everystep=false).u[end]

t_eval = 0:0.2:50.0
sols_173 = []; sols_183 = []
for (di, ld) in enumerate(logdoses)
    S = S_fit(ld); C = C_fit(ld)
    push!(sols_183, solve(ODEProblem(ode_fit!, copy(u0_fit), (0.0, 50.0), [S, 0.0]),
                          Tsit5(), saveat=t_eval))
    push!(sols_173, solve(ODEProblem(ode_fit!, copy(u0_fit), (0.0, 50.0), [S, C]),
                          Tsit5(), saveat=t_eval))
end

# ══════════════════════════════════════════════════════════════════════════════
# Plot: 2 rows × 4 cols
# Row 1: time evolution (fold-change from baseline) at 0, 2k, 32k, 128k MOI
# Row 2: dose-response fits vs data
# ══════════════════════════════════════════════════════════════════════════════

var_names = ["P (PRNP)", "F (Inflammatory)"]
var_colors = [:cornflowerblue, :tomato]

fig = Figure(size=(14inch, 8inch), fontsize=12pt)

# Row 1: time evolution (normalized to baseline)
show_di = [1, 3, 5, 6]  # 0, 2k, 32k, 128k
for (col, di) in enumerate(show_di)
    ax = Axis(fig[1, col],
        title="$(dose_labels[di]) MOI",
        xlabel=col == 2 ? "Time (a.u.)" : "",
        ylabel=col == 1 ? "Fold change" : "",
        topspinevisible=false, rightspinevisible=false)

    for vi in 1:2
        t = sols_173[di].t
        y173 = [sols_173[di].u[ti][vi] / u0_fit[vi] for ti in eachindex(t)]
        y183 = [sols_183[di].u[ti][vi] / u0_fit[vi] for ti in eachindex(t)]
        lines!(ax, t, y173, color=var_colors[vi], linewidth=2)
        lines!(ax, t, y183, color=var_colors[vi], linewidth=1, linestyle=:dash)
    end
    hlines!(ax, [1.0], color=:gray80, linestyle=:dot, linewidth=0.5)
end

# Legend
entries = vcat(
    [[LineElement(color=var_colors[vi], linewidth=2)] for vi in 1:2],
    [[LineElement(color=:black, linewidth=2)],
     [LineElement(color=:black, linewidth=1, linestyle=:dash)]]
)
labels = vcat(var_names, ["173 (CHARM)", "183 (AAV)"])
Legend(fig[1, 5], entries, labels, framevisible=false, labelsize=9pt)

# Row 2: dose-response
dr_panels = [
    ("PRNP", 1, ["PRNP"]),
    ("Inflammatory", 2, ["CXCL6", "IL1B", "C3", "CXCL1"]),
    ("Inputs", nothing, nothing),
]

for (col, (title, vi, genes)) in enumerate(dr_panels)
    ax = Axis(fig[2, col],
        title=title, xlabel="MOI",
        ylabel=col == 1 ? "Fold change" : "",
        xticks=(logdoses[2:end], dose_labels[2:end]),
        topspinevisible=false, rightspinevisible=false)

    if title == "Inputs"
        # Show stress and CHARM input signals
        ld_fine = range(logdoses[1], logdoses[end], length=100)
        lines!(ax, collect(ld_fine), [S_fit(ld) for ld in ld_fine],
               color=:tomato, linewidth=2, label="AAV stress")
        lines!(ax, collect(ld_fine), [C_fit(ld) for ld in ld_fine],
               color=:cornflowerblue, linewidth=2, label="CHARM KD")
        # Show PrP×I* gate at steady state for both constructs
        K_mod = exp(θ_opt[5])
        mod173 = [ss_173[di][1] / (K_mod + ss_173[di][1]) for di in 1:n_d]
        mod183 = [ss_183[di][1] / (K_mod + ss_183[di][1]) for di in 1:n_d]
        lines!(ax, logdoses, mod173, color=:seagreen, linewidth=2, label="PrP×I* mod (173)")
        lines!(ax, logdoses, mod183, color=:seagreen, linewidth=1, linestyle=:dash, label="PrP×I* mod (183)")
        axislegend(ax, position=:ct, framevisible=false, labelsize=7pt)
    else
        # Model curves
        m173 = [ss_173[di][vi] / u0_fit[vi] for di in 1:n_d]
        m183 = [ss_183[di][vi] / u0_fit[vi] for di in 1:n_d]
        lines!(ax, logdoses, m173, color=var_colors[vi], linewidth=2, label="173")
        lines!(ax, logdoses, m183, color=var_colors[vi], linewidth=1, linestyle=:dash, label="183")

        # Data overlay
        markers = [:circle, :utriangle, :diamond, :rect]
        for (gi, gene) in enumerate(genes)
            d173, d183 = get_profile(gene)
            isnothing(d173) && continue
            mk = markers[mod1(gi, length(markers))]
            scatter!(ax, logdoses, d173, color=var_colors[vi], markersize=7, marker=mk,
                     label=length(genes) > 1 ? gene : nothing)
            scatter!(ax, logdoses, d183, color=(:gray50, 0.5), markersize=7, marker=mk)
        end

        if col == 1
            axislegend(ax, position=:lb, framevisible=false, labelsize=8pt)
        elseif col == 2
            axislegend(ax, position=:lb, framevisible=false, labelsize=7pt, nbanks=2)
        end
    end

    hlines!(ax, [1.0], color=:gray80, linestyle=:dot, linewidth=0.5)
    xlims!(ax, logdoses[1] - 0.5, logdoses[end] + 0.5)
end

rowgap!(fig.layout, 20)
colgap!(fig.layout, 12)

save("benchmark/fig_ode_model.png", fig, px_per_unit=300/inch)
println("\nSaved: benchmark/fig_ode_model.png")
