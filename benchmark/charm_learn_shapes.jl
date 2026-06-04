#!/usr/bin/env julia
# Learn CHARM and toxicity sigmoid shapes via PhaseSkate HMC.
# Hand-written log-density and gradient — no Enzyme, no allocations in hot path.
#
# Parameters (8 unconstrained):
#   q[1:2] → theta[3] (simplex via stick-breaking)
#   q[3]   → logec50_charm
#   q[4]   → logec50_tox
#   q[5]   → log_hill_tox
#   q[6]   → log_sigma_charm
#   q[7]   → log_sigma_tox

using Pkg; Pkg.activate("/Users/dsprague/Documents/Projects/PhaseSkate")
using PhaseSkate
using Printf
using Statistics: mean

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

# ══════════════════════════════════════════════════════════════════════════════
# Data loading (same as before)
# ══════════════════════════════════════════════════════════════════════════════

println("Loading data...")

lut = load_lut()
gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
disp_map = load_dispersions()

act_nums = sort([n for (n,s) in lut if s.construct == "PRNP173"])
K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)
doses_act = Float64[lut[n].moi for n in act_nums]
ns_act = length(act_nums)

unique_doses = sort(unique(doses_act))
n_doses = length(unique_doses)
logdoses_vec = log2.(unique_doses .+ 1.0)
dose_groups = [findall(doses_act .== d) for d in unique_doses]
n_reps = length(dose_groups[1])

function compute_sf(K)
    n_s, n_g = size(K)
    lc = log.(K .+ 1.0)
    gm = exp.(vec(sum(lc, dims=1) ./ n_s))
    r = (K .+ 1.0) ./ gm'
    s = vec(mapslices(row -> (sr = sort(row); sr[(length(sr)+1)÷2]), r, dims=2))
    s ./= exp(sum(log, s) / n_s)
    s
end
sf_act = compute_sf(K_act)

ctrl_idx = findall(doses_act .== 0.0)
fi = Int[]
for j in 1:length(gene_ids)
    mean(K_act[i, j] for i in ctrl_idx) >= 10 || continue
    haskey(disp_map, gene_ids[j]) || continue
    push!(fi, j)
end
nf = length(fi)

# Precompute G × D dose means, phi, log_baseline
DM = Matrix{Float64}(undef, nf, n_doses)
PHI = Vector{Float64}(undef, nf)
LB = Vector{Float64}(undef, nf)

for (idx, gi) in enumerate(fi)
    for (di, grp) in enumerate(dose_groups)
        DM[idx, di] = mean(K_act[i, gi] / sf_act[i] for i in grp)
    end
    PHI[idx] = 1.0 / disp_map[gene_ids[gi]]
    LB[idx] = log(max(DM[idx, 1], 0.5))
end

beta_grid = collect(-4.0:0.15:1.5)
n_beta = length(beta_grid)
log_dbeta = log(beta_grid[2] - beta_grid[1])

@printf("Genes: %d, Doses: %d, β grid: %d\n", nf, n_doses, n_beta)

# ══════════════════════════════════════════════════════════════════════════════
# Precompute per-gene null log-likelihoods (constant, don't depend on params)
# ══════════════════════════════════════════════════════════════════════════════

function nb2_lpdf(y, mu, phi)
    mu = max(mu, 1e-10)
    PhaseSkate._loggamma(y + phi) - PhaseSkate._loggamma(y + 1.0) -
    PhaseSkate._loggamma(phi) + phi * log(phi / (phi + mu)) + y * log(mu / (phi + mu))
end

ll_null_precomputed = Vector{Float64}(undef, nf)
for g in 1:nf
    ll = 0.0
    mu0 = exp(LB[g])
    for d in 1:n_doses
        ll += n_reps * nb2_lpdf(DM[g, d], mu0, PHI[g])
    end
    ll_null_precomputed[g] = ll
end

# ══════════════════════════════════════════════════════════════════════════════
# Stick-breaking simplex transform
# ══════════════════════════════════════════════════════════════════════════════

@inline function stick_break(z1, z2)
    # unconstrained z1, z2 → simplex theta[1:3]
    s1 = 1.0 / (1.0 + exp(-z1))
    s2 = 1.0 / (1.0 + exp(-z2))
    t1 = s1
    t2 = (1.0 - t1) * s2
    t3 = 1.0 - t1 - t2
    return t1, t2, t3
end

@inline function stick_break_logJ(z1, z2)
    # Jacobian of stick-breaking transform
    s1 = 1.0 / (1.0 + exp(-z1))
    s2 = 1.0 / (1.0 + exp(-z2))
    log(s1 * (1.0 - s1)) + log((1.0 - s1) * s2 * (1.0 - s2))
end

# ══════════════════════════════════════════════════════════════════════════════
# Log-density and gradient (zero allocations, pure scalars)
# ══════════════════════════════════════════════════════════════════════════════

const DIM = 7

function logdensity(q::Vector{Float64})
    # Unpack
    z1, z2 = q[1], q[2]
    logec50_c = q[3]
    logec50_t = q[4]
    log_hill_t = q[5]
    log_sigma_c = q[6]
    log_sigma_t = q[7]

    t1, t2, t3 = stick_break(z1, z2)
    hill_t = exp(log_hill_t)
    sigma_c = exp(log_sigma_c)
    sigma_t = exp(log_sigma_t)

    log_t1 = log(max(t1, 1e-300))
    log_t2 = log(max(t2, 1e-300))
    log_t3 = log(max(t3, 1e-300))

    # Priors
    lp = stick_break_logJ(z1, z2)  # Jacobian
    lp += -0.5 * (logec50_c - 12.0)^2 / 4.0
    lp += -0.5 * (logec50_t - 16.0)^2 / 4.0
    lp += -0.5 * (log_hill_t - 1.0)^2 / 0.25
    lp += -0.5 * (log_sigma_c + 0.5)^2 / 1.0
    lp += -0.5 * (log_sigma_t + 0.5)^2 / 1.0

    # Per-gene: marginalize β, then log_mix over classes
    for g in 1:nf
        ll_null = ll_null_precomputed[g]

        # CHARM: logsumexp over β grid
        lse_c = -1e10
        for bi in 1:n_beta
            b = beta_grid[bi]
            ll = -0.5 * b^2 / (sigma_c^2) - log(sigma_c) - 0.5 * log(2π)
            for d in 1:n_doses
                frac = 1.0 / (1.0 + exp(-(logdoses_vec[d] - logec50_c)))
                mu = exp(LB[g] + b * frac)
                ll += n_reps * nb2_lpdf(DM[g, d], mu, PHI[g])
            end
            if ll > lse_c
                lse_c = ll + log(1.0 + exp(lse_c - ll))
            else
                lse_c = lse_c + log(1.0 + exp(ll - lse_c))
            end
        end
        lse_c += log_dbeta

        # Tox: logsumexp over β grid
        lse_t = -1e10
        for bi in 1:n_beta
            b = beta_grid[bi]
            ll = -0.5 * b^2 / (sigma_t^2) - log(sigma_t) - 0.5 * log(2π)
            for d in 1:n_doses
                frac = 1.0 / (1.0 + exp(-hill_t * (logdoses_vec[d] - logec50_t)))
                mu = exp(LB[g] + b * frac)
                ll += n_reps * nb2_lpdf(DM[g, d], mu, PHI[g])
            end
            if ll > lse_t
                lse_t = ll + log(1.0 + exp(lse_t - ll))
            else
                lse_t = lse_t + log(1.0 + exp(ll - lse_t))
            end
        end
        lse_t += log_dbeta

        # log_mix: log(t1*exp(ll_null) + t2*exp(lse_c) + t3*exp(lse_t))
        a = log_t1 + ll_null
        b_val = log_t2 + lse_c
        c = log_t3 + lse_t
        mx = max(a, b_val, c)
        lp += mx + log(exp(a - mx) + exp(b_val - mx) + exp(c - mx))
    end

    return lp
end

function logdensity_and_gradient!(g::Vector{Float64}, model, q::Vector{Float64})
    # Finite differences (fast for 7 dims, ~14 evaluations)
    lp = logdensity(q)
    eps = 1e-5
    for i in 1:DIM
        q[i] += eps
        lp_plus = logdensity(q)
        q[i] -= 2eps
        lp_minus = logdensity(q)
        q[i] += eps  # restore
        g[i] = (lp_plus - lp_minus) / (2eps)
    end
    return lp, true
end

# ══════════════════════════════════════════════════════════════════════════════
# Test
# ══════════════════════════════════════════════════════════════════════════════

println("Testing log-density...")
q0 = zeros(DIM)
t0 = time()
lp0 = logdensity(q0)
t_eval = time() - t0
@printf("log_prob = %.2f (%.1f ms)\n", lp0, t_eval * 1000)

g0 = zeros(DIM)
t0 = time()
logdensity_and_gradient!(g0, nothing, copy(q0))
t_grad = time() - t0
@printf("gradient = %s (%.1f ms)\n", join([@sprintf("%.2f", x) for x in g0], ", "), t_grad * 1000)

# ══════════════════════════════════════════════════════════════════════════════
# Build ModelLogDensity and sample
# ══════════════════════════════════════════════════════════════════════════════

model = ModelLogDensity(DIM, logdensity, q -> q)  # no constrain needed

println("\nSampling with NUTS (hand-written gradient)...")
@time ch = sample(model, 500; warmup=300, chains=4, seed=42, grad=logdensity_and_gradient!)

# ══════════════════════════════════════════════════════════════════════════════
# Results: extract posterior means from raw chains
# ══════════════════════════════════════════════════════════════════════════════

println("\n" * "="^60)
println("POSTERIOR SUMMARY")
println("="^60)

# ch is a Chains object; extract raw samples
# Parameters: q[1:2] → theta, q[3] → ec50_c, q[4] → ec50_t, q[5] → log_hill_t, q[6:7] → log_sigma

raw = ch.data  # (n_samples, dim, n_chains)
ns_samples = size(raw, 1)
nc_chains = size(raw, 3)

# Compute posterior means in constrained space
theta_samples = zeros(3)
ec50c_samples = Float64[]
ec50t_samples = Float64[]
hillt_samples = Float64[]
sc_samples = Float64[]
st_samples = Float64[]

for chain in 1:nc_chains
    for s in 1:ns_samples
        z1, z2 = raw[s, 1, chain], raw[s, 2, chain]
        t1, t2, t3 = stick_break(z1, z2)
        theta_samples .+= [t1, t2, t3]
        push!(ec50c_samples, raw[s, 3, chain])
        push!(ec50t_samples, raw[s, 4, chain])
        push!(hillt_samples, exp(raw[s, 5, chain]))
        push!(sc_samples, exp(raw[s, 6, chain]))
        push!(st_samples, exp(raw[s, 7, chain]))
    end
end
n_total_samples = ns_samples * nc_chains
theta_samples ./= n_total_samples

@printf("  π = (%.4f, %.4f, %.4f)  [null, charm, tox]\n", theta_samples...)

ec50c = mean(ec50c_samples)
@printf("  CHARM: EC50 = %.0f MOI (log2 = %.2f ± %.2f), Hill = 1.0 (fixed)\n",
        2^ec50c - 1, ec50c, sqrt(var(ec50c_samples)))

ec50t = mean(ec50t_samples)
hillt = mean(hillt_samples)
@printf("  Tox:   EC50 = %.0f MOI (log2 = %.2f ± %.2f), Hill = %.2f ± %.2f\n",
        2^ec50t - 1, ec50t, sqrt(var(ec50t_samples)), hillt, sqrt(var(hillt_samples)))

@printf("  σ_charm = %.3f ± %.3f\n", mean(sc_samples), sqrt(var(sc_samples)))
@printf("  σ_tox   = %.3f ± %.3f\n", mean(st_samples), sqrt(var(st_samples)))

function var(x)
    m = mean(x)
    sum((xi - m)^2 for xi in x) / (length(x) - 1)
end

println("\nLearned shapes at each dose:")
@printf("  %-6s", "Dose")
for d in unique_doses; @printf(" %7.0f", d); end
println()
@printf("  %-6s", "CHARM")
for di in 1:n_doses
    @printf(" %7.3f", 1.0 / (1.0 + exp(-(logdoses_vec[di] - ec50c))))
end
println()
@printf("  %-6s", "Tox")
for di in 1:n_doses
    @printf(" %7.3f", 1.0 / (1.0 + exp(-hillt * (logdoses_vec[di] - ec50t))))
end
println()

@printf("\nMin ESS: %.0f\n", min_ess(ch))
