#!/usr/bin/env julia
# Three-class CHARM mixture model via PhaseSkate (full Bayesian HMC)
#
# For each gene g with counts y_g at 6 doses × 6 reps in PRNP173:
#   z_g ~ Categorical(π)          # null / charm / tox
#   β_g ~ N(0, σ²_k)             # effect size given class k
#   y_gi ~ NegBin(μ_gi, ϕ_g)     # observation model
#
# We marginalize over z_g (continuous mixture) and sample the global
# parameters (π, σ²) and per-gene β via HMC.
#
# Since PhaseSkate doesn't support discrete parameters, we marginalize
# z_g analytically via log_mix.

using Pkg; Pkg.activate("/Users/dsprague/Documents/Projects/PhaseSkate")
using PhaseSkate
using Printf
using Statistics: mean, median
using Random

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

# ══════════════════════════════════════════════════════════════════════════════
# Load data + shapes (same as charm_mixture.jl)
# ══════════════════════════════════════════════════════════════════════════════

lut = load_lut()
gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
disp_map = load_dispersions()

act_nums = sort([n for (n,s) in lut if s.construct == "PRNP173"])
ref_nums = sort([n for (n,s) in lut if s.construct == "PRNP183"])

K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)
K_ref = build_count_matrix(ref_nums, col_nums, count_cols, lines)
doses_act = Float64[lut[n].moi for n in act_nums]
ns_act = length(act_nums)

unique_doses = sort(unique(doses_act))
n_doses = length(unique_doses)
logdoses = log2.(unique_doses .+ 1.0)

# Size factors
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
sf_ref = compute_sf(K_ref)

# Filter to expressed genes
ctrl_idx = findall(doses_act .== 0.0)
n_genes_total = length(gene_ids)
ctrl_mean = Float64[mean(K_act[i,j] for i in ctrl_idx)/length(ctrl_idx) for j in 1:n_genes_total]
fi = findall(ctrl_mean .>= 50.0)  # higher threshold for HMC (fewer genes)
nf = length(fi)

# Dose group indices
doses_ref = Float64[lut[n].moi for n in ref_nums]
dose_groups_act = [findall(doses_act .== d) for d in unique_doses]
dose_groups_ref = [findall(doses_ref .== d) for d in unique_doses]

# CHARM shape from PRNP
prnp_idx = findfirst(==("PRNP"), gene_names)
prnp_frac = zeros(n_doses)
for (di, d) in enumerate(unique_doses)
    act_mean = mean(K_act[i, prnp_idx] / sf_act[i] for i in dose_groups_act[di])
    ref_mean = max(mean(K_ref[i, prnp_idx] / sf_ref[i] for i in dose_groups_ref[di]), 0.5)
    prnp_frac[di] = act_mean / ref_mean
end
prnp_frac ./= prnp_frac[1]

prnp_logec50 = let best_sse = Inf, best_ec50 = 12.0
    emax = minimum(prnp_frac) - 1.0
    for ec50 in 8.0:0.1:16.0
        sse = sum((prnp_frac[i] - (1.0 + emax / (1.0 + exp(-(logdoses[i] - ec50)))))^2 for i in 1:n_doses)
        if sse < best_sse
            best_sse = sse
            best_ec50 = ec50
        end
    end
    best_ec50
end

f_charm = [1.0 / (1.0 + exp(-(logdoses[di] - prnp_logec50))) for di in 1:n_doses]

# Tox shape from 183
tox_genes_idx = Int[]
for gi in fi
    baseline = mean(K_ref[i, gi] / sf_ref[i] for i in dose_groups_ref[1])
    high = mean(K_ref[i, gi] / sf_ref[i] for i in dose_groups_ref[end])
    baseline < 5 && continue
    lfc = log2(max(high, 0.5) / max(baseline, 0.5))
    abs(lfc) > 0.5 && push!(tox_genes_idx, gi)
end

tox_magnitude = zeros(n_doses)
for gi in tox_genes_idx
    baseline = max(mean(K_ref[i, gi] / sf_ref[i] for i in dose_groups_ref[1]), 0.5)
    for di in 1:n_doses
        val = mean(K_ref[i, gi] / sf_ref[i] for i in dose_groups_ref[di])
        tox_magnitude[di] += abs(log2(max(val, 0.5) / baseline))
    end
end
tox_magnitude ./= max(length(tox_genes_idx), 1)

(tox_ec50, tox_hill) = let best_sse = Inf, best_ec50 = 16.0, best_hill = 3.0
    emax = maximum(tox_magnitude)
    for hill in 1.0:0.5:6.0, ec50 in 12.0:0.2:18.0
        sse = sum((tox_magnitude[i] - emax / (1.0 + exp(-hill * (logdoses[i] - ec50))))^2 for i in 1:n_doses)
        if sse < best_sse; best_sse = sse; best_ec50 = ec50; best_hill = hill; end
    end
    (best_ec50, best_hill)
end

f_tox = [1.0 / (1.0 + exp(-tox_hill * (logdoses[di] - tox_ec50))) for di in 1:n_doses]

@printf("CHARM shape: %s\n", join([@sprintf("%.3f", f) for f in f_charm], ", "))
@printf("Tox shape:   %s\n", join([@sprintf("%.3f", f) for f in f_tox], ", "))
@printf("Genes: %d\n", nf)

# Build per-sample shape vectors and data arrays
charm_shape = Float64[f_charm[findfirst(==(doses_act[i]), unique_doses)] for i in 1:ns_act]
tox_shape = Float64[f_tox[findfirst(==(doses_act[i]), unique_doses)] for i in 1:ns_act]
log_sf = log.(sf_act)

# Collect counts and dispersions
Y = Matrix{Float64}(undef, nf, ns_act)
phi_vec = Vector{Float64}(undef, nf)  # phi = 1/alpha (Stan convention: larger = less overdispersed)
for idx in 1:nf
    gi = fi[idx]
    for i in 1:ns_act
        Y[idx, i] = Float64(K_act[i, gi])
    end
    alpha = get(disp_map, gene_ids[gi], 0.1)
    phi_vec[idx] = 1.0 / alpha
end

# ══════════════════════════════════════════════════════════════════════════════
# PhaseSkate model
# ══════════════════════════════════════════════════════════════════════════════

@skate CharmMixture begin
    @constants begin
        G::Int                        # number of genes
        S::Int                        # number of samples
        Y::Matrix{Float64}           # G × S counts
        phi::Vector{Float64}         # G dispersions (1/alpha)
        log_sf::Vector{Float64}      # S log size factors
        charm_shape::Vector{Float64} # S charm sigmoid values
        tox_shape::Vector{Float64}   # S tox sigmoid values
    end

    @params begin
        # Mixing proportions (3 classes: null, charm, tox)
        theta = param(Vector{Float64}, 3; simplex = true)

        # Per-gene baseline log-expression
        mu = param(Vector{Float64}, G)

        # Per-gene effect sizes (used by charm/tox classes)
        beta = param(Vector{Float64}, G)

        # Prior SDs for effect sizes
        sigma_charm = param(Float64; lower = 0.0)
        sigma_tox = param(Float64; lower = 0.0)
    end

    @logjoint begin
        # Priors on mixing proportions
        target += dirichlet_lpdf(theta, 1.0)

        # Priors on effect size SDs
        target += exponential_lpdf(sigma_charm, 1.0)
        target += exponential_lpdf(sigma_tox, 1.0)

        # Per-gene
        for g in 1:G
            # Prior on baseline
            target += normal_lpdf(mu[g], 5.0, 3.0)

            # Marginalize over class assignment via log_mix
            target += log_mix(theta) do k
                if k == 1
                    # Null: flat, beta not used
                    ll = 0.0
                    for s in 1:S
                        mu_gs = exp(mu[g] + log_sf[s])
                        ll += neg_binomial_2_lpdf(Y[g, s], mu_gs, phi[g])
                    end
                    ll + normal_lpdf(beta[g], 0.0, 0.5)  # weak prior, keeps beta near 0
                elseif k == 2
                    # CHARM
                    ll = 0.0
                    for s in 1:S
                        mu_gs = exp(mu[g] + beta[g] * charm_shape[s] + log_sf[s])
                        ll += neg_binomial_2_lpdf(Y[g, s], mu_gs, phi[g])
                    end
                    ll + normal_lpdf(beta[g], 0.0, sigma_charm)
                else
                    # Toxicity
                    ll = 0.0
                    for s in 1:S
                        mu_gs = exp(mu[g] + beta[g] * tox_shape[s] + log_sf[s])
                        ll += neg_binomial_2_lpdf(Y[g, s], mu_gs, phi[g])
                    end
                    ll + normal_lpdf(beta[g], 0.0, sigma_tox)
                end
            end
        end
    end
end

# ══════════════════════════════════════════════════════════════════════════════
# Fit
# ══════════════════════════════════════════════════════════════════════════════

d = CharmMixtureData(
    G = nf, S = ns_act,
    Y = Y, phi = phi_vec,
    log_sf = log_sf,
    charm_shape = charm_shape,
    tox_shape = tox_shape
)

m = make(d)
@printf("Model dimension: %d\n", m.dim)

println("\nSampling with NUTS...")
@time ch = sample(m, 1000; warmup=500, chains=4, seed=42)

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

println("\nMixing proportions:")
theta_mean = mean(ch, :theta)
@printf("  π_null  = %.4f\n", theta_mean[1])
@printf("  π_charm = %.4f\n", theta_mean[2])
@printf("  π_tox   = %.4f\n", theta_mean[3])

println("\nEffect size SDs:")
@printf("  σ_charm = %.4f\n", mean(ch, :sigma_charm))
@printf("  σ_tox   = %.4f\n", mean(ch, :sigma_tox))

# Per-gene: classify by which component has highest responsibility
# (would need to compute per-gene PIPs from posterior — approximate from beta)
beta_mean = mean(ch, :beta)
mu_mean = mean(ch, :mu)

TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

println("\nKNOWN TRUE POSITIVES:")
for gene in TPS
    gidx = findfirst(==(gene), gene_names)
    isnothing(gidx) && continue
    idx = findfirst(==(gidx), fi)
    isnothing(idx) && continue
    @printf("  %-10s  β=%.4f  μ=%.4f\n", gene, beta_mean[idx], mu_mean[idx])
end

# Top genes by |beta|
order = sortperm(abs.(beta_mean), rev=true)
println("\nTop 30 genes by |β|:")
@printf("%-5s %-15s %8s %8s\n", "Rank", "Gene", "β_mean", "μ_mean")
for (r, idx) in enumerate(order[1:min(30, nf)])
    g = gene_names[fi[idx]]
    tp = g in TPS ? " ***" : ""
    @printf("%-5d %-15s %8.4f %8.4f%s\n", r, g, beta_mean[idx], mu_mean[idx], tp)
end
