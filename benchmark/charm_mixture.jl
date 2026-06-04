#!/usr/bin/env julia
# Three-class spike-and-slab: null / CHARM / toxicity
# Uses precomputed DESeq2 dispersions. NB profile likelihood per gene.

using Printf
using Statistics: mean, var, median
using SpecialFunctions: logabsgamma

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

const LOG2 = log(2.0)

# ══════════════════════════════════════════════════════════════════════════════
# NB log-PMF
# ══════════════════════════════════════════════════════════════════════════════

@inline function nb_logpmf(k::Float64, mu::Float64, theta::Float64)
    mu = max(mu, 1e-10)
    logabsgamma(k + theta)[1] - logabsgamma(k + 1.0)[1] -
    logabsgamma(theta)[1] + theta * log(theta / (theta + mu)) +
    k * log(mu / (theta + mu))
end

# ══════════════════════════════════════════════════════════════════════════════
# Load data
# ══════════════════════════════════════════════════════════════════════════════

t_total = time()

lut = load_lut()
gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
disp_map = load_dispersions()
n_genes_total = length(gene_ids)

act_nums = sort([n for (n,s) in lut if s.construct == "PRNP173"])
ref_nums = sort([n for (n,s) in lut if s.construct == "PRNP183"])

K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)
K_ref = build_count_matrix(ref_nums, col_nums, count_cols, lines)

doses_act = Float64[lut[n].moi for n in act_nums]
doses_ref = Float64[lut[n].moi for n in ref_nums]
ns_act = length(act_nums)
ns_ref = length(ref_nums)

unique_doses = sort(unique(doses_act))
n_doses = length(unique_doses)
logdoses = log2.(unique_doses .+ 1.0)

# Size factors (simple median-of-ratios on active)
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

# Filter
ctrl_idx = findall(doses_act .== 0.0)
ctrl_mean = Float64[mean(K_act[i,j] for i in ctrl_idx)/length(ctrl_idx) for j in 1:n_genes_total]
fi = findall(ctrl_mean .>= 10.0)
nf = length(fi)
@printf("Genes: %d, Active samples: %d\n", nf, ns_act)

# Dose group indices (within active construct)
dose_groups_act = [findall(doses_act .== d) for d in unique_doses]
dose_groups_ref = [findall(doses_ref .== d) for d in unique_doses]

# ══════════════════════════════════════════════════════════════════════════════
# Learn CHARM shape from PRNP
# ══════════════════════════════════════════════════════════════════════════════

println("\n── Learning shapes ──")

prnp_idx = findfirst(==("PRNP"), gene_names)

# PRNP reference-normalized fraction at each dose
prnp_frac = zeros(n_doses)
for (di, d) in enumerate(unique_doses)
    act_mean = mean(K_act[i, prnp_idx] / sf_act[i] for i in dose_groups_act[di])
    ref_mean = max(mean(K_ref[i, prnp_idx] / sf_ref[i] for i in dose_groups_ref[di]), 0.5)
    prnp_frac[di] = act_mean / ref_mean
end
prnp_frac ./= prnp_frac[1]

# Fit sigmoid to PRNP: frac = 1 + emax / (1 + exp(-(logdose - logec50)))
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

# CHARM sigmoid shape (Hill = 1)
f_charm = [1.0 / (1.0 + exp(-(logdoses[di] - prnp_logec50))) for di in 1:n_doses]

@printf("PRNP EC50: %.0f MOI (log2 = %.2f)\n", 2^prnp_logec50 - 1, prnp_logec50)
@printf("f_charm: %s\n", join([@sprintf("%.3f", f) for f in f_charm], ", "))

# ══════════════════════════════════════════════════════════════════════════════
# Learn toxicity shape from 183 dose-responsive genes
# ══════════════════════════════════════════════════════════════════════════════

# Quick test: which genes change in 183 between 0k and 128k?
# Use fold change + minimum count threshold
tox_genes = Int[]
tox_up = Int[]
tox_down = Int[]

for gi in fi
    baseline = mean(K_ref[i, gi] / sf_ref[i] for i in dose_groups_ref[1])
    high = mean(K_ref[i, gi] / sf_ref[i] for i in dose_groups_ref[end])
    baseline < 5 && continue
    lfc = log2(max(high, 0.5) / max(baseline, 0.5))
    if abs(lfc) > 0.5  # simple threshold
        push!(tox_genes, gi)
        push!(lfc > 0 ? tox_up : tox_down, gi)
    end
end

@printf("183 dose-responsive: %d (up: %d, down: %d)\n",
        length(tox_genes), length(tox_up), length(tox_down))

# Mean absolute deviation profile of tox genes in 183
tox_magnitude = zeros(n_doses)
for gi in tox_genes
    baseline = max(mean(K_ref[i, gi] / sf_ref[i] for i in dose_groups_ref[1]), 0.5)
    for di in 1:n_doses
        val = mean(K_ref[i, gi] / sf_ref[i] for i in dose_groups_ref[di])
        tox_magnitude[di] += abs(log2(max(val, 0.5) / baseline))
    end
end
tox_magnitude ./= max(length(tox_genes), 1)

@printf("Tox magnitude: %s\n", join([@sprintf("%.4f", t) for t in tox_magnitude], ", "))

# Fit sigmoid to tox magnitude
(best_ec50_t, best_hill_t) = let best_sse = Inf, best_ec50 = 16.0, best_hill = 3.0
    emax = maximum(tox_magnitude)
    for hill in 1.0:0.5:6.0
        for ec50 in 12.0:0.2:18.0
            sse = sum((tox_magnitude[i] - emax / (1.0 + exp(-hill * (logdoses[i] - ec50))))^2 for i in 1:n_doses)
            if sse < best_sse
                best_sse = sse
                best_ec50 = ec50
                best_hill = hill
            end
        end
    end
    (best_ec50, best_hill)
end

f_tox = [1.0 / (1.0 + exp(-best_hill_t * (logdoses[di] - best_ec50_t))) for di in 1:n_doses]

@printf("Tox EC50: %.0f MOI (log2 = %.2f), Hill = %.1f\n",
        2^best_ec50_t - 1, best_ec50_t, best_hill_t)
@printf("f_tox:   %s\n", join([@sprintf("%.3f", f) for f in f_tox], ", "))

cor_shapes = let
    m1 = mean(f_charm); m2 = mean(f_tox)
    c1 = f_charm .- m1; c2 = f_tox .- m2
    sum(c1 .* c2) / sqrt(sum(c1.^2) * sum(c2.^2))
end
@printf("Cor(f_charm, f_tox): %.3f\n", cor_shapes)

# Expand shapes to per-sample vectors
charm_shape_samples = [f_charm[findfirst(==(doses_act[i]), unique_doses)] for i in 1:ns_act]
tox_shape_samples = [f_tox[findfirst(==(doses_act[i]), unique_doses)] for i in 1:ns_act]

# ══════════════════════════════════════════════════════════════════════════════
# Laplace marginal likelihoods
# ══════════════════════════════════════════════════════════════════════════════

# Null: flat, single intercept. Marginal = profile (1 param, weak prior).
function null_loglik(counts, sf, theta)
    mu_hat = max(sum(counts) / sum(sf), 0.1)
    ll = 0.0
    @inbounds for i in eachindex(counts)
        ll += nb_logpmf(counts[i], mu_hat * sf[i], theta)
    end
    ll
end

# Alternative (charm or tox): log(mu_i) = lb + beta * shape_i
# Prior: lb ~ N(log(mean_count), 3²), beta ~ N(0, σ²_beta)
# MAP + Laplace approximation of marginal likelihood.
#
# log p(data | class) ≈ log p(data | θ_MAP) + log p(θ_MAP) + (d/2)log(2π) - (1/2)log|H|

function neglogpost(lb, beta, counts, sf, theta, shape, sigma2_beta)
    n = length(counts)
    nll = 0.0
    @inbounds for i in 1:n
        mu = max(exp(lb + beta * shape[i]) * sf[i], 1e-10)
        nll -= nb_logpmf(counts[i], mu, theta)
    end
    # Priors
    nll += 0.5 * beta^2 / sigma2_beta   # beta ~ N(0, σ²)
    nll += 0.5 * (lb - 5.0)^2 / 9.0     # lb ~ N(5, 3²) — weak
    return nll
end

function marginal_loglik(counts, sf, theta, shape, sigma2_beta)
    n = length(counts)
    mu_hat = max(sum(counts) / sum(sf), 0.1)
    lb0 = log(mu_hat)

    # MAP via grid search (coarse then fine)
    best_nll = Inf
    best_lb = lb0
    best_beta = 0.0

    @inbounds for bi in -40:1:10
        beta = bi * 0.1
        for li in -10:1:10
            lb = lb0 + li * 0.1
            nll = neglogpost(lb, beta, counts, sf, theta, shape, sigma2_beta)
            if nll < best_nll
                best_nll = nll
                best_lb = lb
                best_beta = beta
            end
        end
    end

    # Refine
    @inbounds for bi in -15:1:15
        beta = best_beta + bi * 0.01
        for li in -10:1:10
            lb = best_lb + li * 0.02
            nll = neglogpost(lb, beta, counts, sf, theta, shape, sigma2_beta)
            if nll < best_nll
                best_nll = nll
                best_lb = lb
                best_beta = beta
            end
        end
    end

    # Hessian at MAP (finite differences)
    eps = 1e-4
    f0 = neglogpost(best_lb, best_beta, counts, sf, theta, shape, sigma2_beta)

    h11 = (neglogpost(best_lb + eps, best_beta, counts, sf, theta, shape, sigma2_beta) -
           2*f0 +
           neglogpost(best_lb - eps, best_beta, counts, sf, theta, shape, sigma2_beta)) / eps^2

    h22 = (neglogpost(best_lb, best_beta + eps, counts, sf, theta, shape, sigma2_beta) -
           2*f0 +
           neglogpost(best_lb, best_beta - eps, counts, sf, theta, shape, sigma2_beta)) / eps^2

    h12 = (neglogpost(best_lb + eps, best_beta + eps, counts, sf, theta, shape, sigma2_beta) -
           neglogpost(best_lb + eps, best_beta - eps, counts, sf, theta, shape, sigma2_beta) -
           neglogpost(best_lb - eps, best_beta + eps, counts, sf, theta, shape, sigma2_beta) +
           neglogpost(best_lb - eps, best_beta - eps, counts, sf, theta, shape, sigma2_beta)) / (4*eps^2)

    # Regularize
    h11 = max(h11, 1e-4)
    h22 = max(h22, 1e-4)
    det_H = h11 * h22 - h12^2
    det_H = max(det_H, 1e-8)

    # Laplace: log p(data|class) ≈ -neglogpost_MAP + log(2π) - 0.5*log|H|
    log_marginal = -best_nll + log(2π) - 0.5 * log(det_H)

    return log_marginal, best_beta
end

# ══════════════════════════════════════════════════════════════════════════════
# EM
# ══════════════════════════════════════════════════════════════════════════════

println("\n── Fitting mixture model ──")

pi_null = 0.95
pi_charm = 0.025
pi_tox = 0.025

# Prior variance on beta: controls sparsity.
# σ²_beta = 1.0 means we expect effects of order ~1 on the log scale.
# Smaller = more sparse (stronger penalty, fewer genes escape null).
sigma2_beta_charm = 1.0
sigma2_beta_tox = 1.0

pip_null = ones(nf)
pip_charm = zeros(nf)
pip_tox = zeros(nf)
beta_charm = zeros(nf)
beta_tox = zeros(nf)
ll_null = zeros(nf)
ll_charm = zeros(nf)
ll_tox = zeros(nf)

n_em = 5

for em in 1:n_em
    t0 = time()

    Threads.@threads for idx in 1:nf
        gi = fi[idx]
        counts = Float64[K_act[i, gi] for i in 1:ns_act]
        maximum(counts) < 5 && continue

        alpha = get(disp_map, gene_ids[gi], 0.1)
        theta = 1.0 / alpha

        # Null (only first EM iteration)
        if em == 1
            ll_null[idx] = null_loglik(counts, sf_act, theta)
        end

        # CHARM: Laplace marginal likelihood
        ll_c, b_c = marginal_loglik(counts, sf_act, theta, charm_shape_samples, sigma2_beta_charm)
        ll_charm[idx] = ll_c
        beta_charm[idx] = b_c

        # Tox: Laplace marginal likelihood
        ll_t, b_t = marginal_loglik(counts, sf_act, theta, tox_shape_samples, sigma2_beta_tox)
        ll_tox[idx] = ll_t
        beta_tox[idx] = b_t

        # Posterior
        log_posts = [log(pi_null) + ll_null[idx],
                     log(pi_charm) + ll_charm[idx],
                     log(pi_tox) + ll_tox[idx]]
        log_max = maximum(log_posts)
        posts = exp.(log_posts .- log_max)
        posts ./= sum(posts)

        pip_null[idx] = posts[1]
        pip_charm[idx] = posts[2]
        pip_tox[idx] = posts[3]
    end

    # M-step: mixing proportions
    global pi_null = mean(pip_null)
    global pi_charm = mean(pip_charm)
    global pi_tox = mean(pip_tox)

    # M-step: update σ²_beta from PIP-weighted variance of MAP betas
    w_c = pip_charm ./ max(sum(pip_charm), 1e-10)
    w_t = pip_tox ./ max(sum(pip_tox), 1e-10)
    global sigma2_beta_charm = max(sum(w_c .* beta_charm.^2), 0.1)
    global sigma2_beta_tox = max(sum(w_t .* beta_tox.^2), 0.1)

    @printf("  EM %d: π=(%.4f, %.4f, %.4f) σ²_β=(%.3f, %.3f) (%.1fs)\n",
            em, pi_null, pi_charm, pi_tox, sigma2_beta_charm, sigma2_beta_tox, time() - t0)
end

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

order_charm = sortperm(pip_charm, rev=true)

@printf("\nFinal: π_null=%.4f, π_charm=%.4f, π_tox=%.4f\n", pi_null, pi_charm, pi_tox)
@printf("PIP_charm > 0.5: %d\n", count(pip_charm .> 0.5))
@printf("PIP_charm > 0.9: %d\n", count(pip_charm .> 0.9))
@printf("PIP_tox > 0.5:   %d\n", count(pip_tox .> 0.5))
@printf("PIP_tox > 0.9:   %d\n", count(pip_tox .> 0.9))

println("\n" * "="^100)
println("TOP CHARM CANDIDATES")
@printf("%-5s %-15s %8s %8s %8s %8s %8s %4s\n",
        "Rank", "Gene", "PIP_chrm", "PIP_tox", "PIP_null", "β_charm", "β_tox", "TP")
println("-"^100)

global rk = 0
for idx in order_charm
    pip_charm[idx] > pip_tox[idx] || continue
    global rk += 1
    rk > 50 && break
    g = gene_names[fi[idx]]
    tp = g in TPS ? "***" : ""
    @printf("%-5d %-15s %8.4f %8.4f %8.4f %8.3f %8.3f %4s\n",
            rk, g, pip_charm[idx], pip_tox[idx], pip_null[idx],
            beta_charm[idx], beta_tox[idx], tp)
end

order_tox = sortperm(pip_tox, rev=true)

println("\n" * "="^100)
println("TOP TOXICITY CANDIDATES")
@printf("%-5s %-15s %8s %8s %8s %8s %8s\n",
        "Rank", "Gene", "PIP_tox", "PIP_chrm", "PIP_null", "β_tox", "β_charm")
println("-"^100)

global rk = 0
for idx in order_tox
    pip_tox[idx] > pip_charm[idx] || continue
    global rk += 1
    rk > 30 && break
    g = gene_names[fi[idx]]
    @printf("%-5d %-15s %8.4f %8.4f %8.4f %8.3f %8.3f\n",
            rk, g, pip_tox[idx], pip_charm[idx], pip_null[idx],
            beta_tox[idx], beta_charm[idx])
end

println("\nKNOWN TRUE POSITIVES:")
for gene in TPS
    gidx = findfirst(==(gene), gene_names)
    isnothing(gidx) && continue
    idx = findfirst(==(gidx), fi)
    isnothing(idx) && continue
    cls = pip_charm[idx] > 0.5 ? "CHARM" : (pip_tox[idx] > 0.5 ? "TOX" : "null")
    @printf("  %-10s  PIP_charm=%.4f  PIP_tox=%.4f  β_charm=%.3f  β_tox=%.3f  → %s\n",
            gene, pip_charm[idx], pip_tox[idx], beta_charm[idx], beta_tox[idx], cls)
end

@printf("\nTotal time: %.1fs (%d threads)\n", time() - t_total, Threads.nthreads())
