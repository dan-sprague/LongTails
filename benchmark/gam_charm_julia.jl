#!/usr/bin/env julia
# NB GLM interaction test for CHARM detection (Julia port of gam_charm.R).
#
# With 6 discrete dose levels, the GAM spline test is equivalent to a
# categorical dose × construct interaction test:
#
#   Full:  count ~ construct * dose_factor + offset(log_sf + log_ref)
#   Null:  count ~ construct + dose_factor + offset(log_sf + log_ref)
#   LRT:   2*(loglik_full - loglik_null) ~ χ²(5)
#
# Same statistical test, no splines needed.

using GLM
using Distributions
using DataFrames
using CategoricalArrays: categorical
using Printf
using Statistics: mean, var, median
using SpecialFunctions: erfc
include(joinpath(@__DIR__, "load_pmjtdj.jl"))

# ══════════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════════

lut = load_lut()
gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
disp_map = load_dispersions()
n_genes = length(gene_ids)

ref_construct = "PRNP183"
act_constructs = ["PRNP173"]

ref_nums = sort([n for (n,s) in lut if s.construct == ref_construct])
act_nums = sort([n for (n,s) in lut if s.construct in act_constructs])

K_ref = build_count_matrix(ref_nums, col_nums, count_cols, lines)
K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)

doses_ref = Float64[lut[n].moi for n in ref_nums]
doses_act = Float64[lut[n].moi for n in act_nums]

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

ns_act = length(doses_act)
ns_ref = length(doses_ref)

# Filter
ctrl_idx = findall(doses_act .== minimum(doses_act))
ctrl_mean = Float64[sum(K_act[i,j] for i in ctrl_idx)/length(ctrl_idx) for j in 1:n_genes]
gene_mask = ctrl_mean .>= 10.0
fi = findall(gene_mask)
nf = length(fi)
println("Genes passing filter: $nf / $n_genes")

# ══════════════════════════════════════════════════════════════════════════════
# Build design matrix (stacked: active then reference)
# ══════════════════════════════════════════════════════════════════════════════

ns_total = ns_act + ns_ref
doses_all = vcat(doses_act, doses_ref)
sf_all_stacked = vcat(sf_act, sf_ref)
construct_all = vcat(fill(1, ns_act), fill(0, ns_ref))  # 1=active, 0=reference

# Dose factor levels
unique_doses = sort(unique(doses_all))
n_doses = length(unique_doses)
dose_map = Dict(d => i for (i, d) in enumerate(unique_doses))
dose_idx_all = Int[dose_map[d] for d in doses_all]

# Build design matrices for null and full models
# Null: intercept + construct + (n_doses-1) dose dummies = 1 + 1 + 5 = 7 columns
# Full: null + (n_doses-1) interaction terms = 7 + 5 = 12 columns

X_null = zeros(ns_total, 1 + 1 + (n_doses - 1))
X_full = zeros(ns_total, 1 + 1 + (n_doses - 1) + (n_doses - 1))

for i in 1:ns_total
    # Intercept
    X_null[i, 1] = 1.0
    X_full[i, 1] = 1.0

    # Construct indicator
    X_null[i, 2] = construct_all[i]
    X_full[i, 2] = construct_all[i]

    # Dose dummies (reference = first dose level)
    di = dose_idx_all[i]
    if di > 1
        X_null[i, 2 + di - 1] = 1.0
        X_full[i, 2 + di - 1] = 1.0
    end

    # Interaction: construct × dose dummies
    if di > 1 && construct_all[i] == 1
        X_full[i, 1 + n_doses + di - 1] = 1.0
    end
end

p_null = size(X_null, 2)
p_full = size(X_full, 2)
df_diff = p_full - p_null  # should be n_doses - 1 = 5

println("Design: $ns_total samples, null=$p_null params, full=$p_full params, df=$df_diff")

# ══════════════════════════════════════════════════════════════════════════════
# Fit all genes using GLM.jl
# ══════════════════════════════════════════════════════════════════════════════

log_sf = log.(sf_all_stacked)

# Build DataFrame for GLM.jl
construct_str = vcat(fill("active", ns_act), fill("reference", ns_ref))
dose_str = string.(Int.(doses_all))

# Precompute baseMeans
ns_comb = ns_act + ns_ref
K_combined = vcat(K_act, K_ref)
sf_comb = compute_sf(K_combined)
baseMeans = Float64[sum(K_combined[i,j]/sf_comb[i] for i in 1:ns_comb)/ns_comb for j in 1:n_genes]

# ══════════════════════════════════════════════════════════════════════════════
# Raw NB IRLS on pre-built design matrices + profile theta
# ══════════════════════════════════════════════════════════════════════════════

using SpecialFunctions: logabsgamma, digamma, trigamma
using LinearAlgebra: Diagonal, cholesky, cholesky!

function nb_irls!(β, X, y, log_offset, theta; n_iter=25)
    n, p = size(X)
    converged = false

    for iter in 1:n_iter
        # Compute mu
        @inbounds for i in 1:n
            eta = log_offset[i]
            for k in 1:p
                eta += X[i,k] * β[k]
            end
            eta = clamp(eta, -20.0, 20.0)
            # Store mu temporarily in a local; build WLS system
        end

        # Build X'WX and X'Wz
        XtWX = zeros(p, p)
        XtWz = zeros(p)

        for i in 1:n
            eta = log_offset[i]
            @inbounds for k in 1:p
                eta += X[i,k] * β[k]
            end
            eta = clamp(eta, -20.0, 20.0)
            mu = exp(eta)
            mu = max(mu, 1e-10)

            w = theta * mu / (theta + mu)
            z_i = (y[i] - mu) / mu  # working residual
            # z = Xβ_part + residual, but we only need X'W(Xβ + residual) = X'W*z_full
            # z_full_i = sum(X[i,k]*β[k]) + z_i

            z_full = zero(eta)
            @inbounds for k in 1:p
                z_full += X[i,k] * β[k]
            end
            z_full += z_i

            @inbounds for a in 1:p
                XtWz[a] += w * X[i,a] * z_full
                for b in a:p
                    XtWX[a,b] += w * X[i,a] * X[i,b]
                end
            end
        end

        # Symmetrize + ridge
        @inbounds for a in 1:p
            XtWX[a,a] += 1e-8
            for b in a+1:p
                XtWX[b,a] = XtWX[a,b]
            end
        end

        # Solve
        β_new = try
            XtWX \ XtWz
        catch
            break
        end

        any(!isfinite, β_new) && break

        maxdiff = 0.0
        @inbounds for k in 1:p
            maxdiff = max(maxdiff, abs(β_new[k] - β[k]))
            β[k] = β_new[k]
        end
        if maxdiff < 1e-8
            converged = true
            break
        end
    end

    # Compute deviance
    dev = 0.0
    @inbounds for i in 1:n
        eta = log_offset[i]
        for k in 1:p
            eta += X[i,k] * β[k]
        end
        eta = clamp(eta, -20.0, 20.0)
        mu = max(exp(eta), 1e-10)
        yi = y[i]

        # NB deviance contribution: 2*(ll_saturated - ll_fitted)
        if yi > 0
            dev += 2.0 * yi * log(yi / mu)
        end
        dev += 2.0 * (yi + theta) * log((mu + theta) / (yi + theta))
    end

    # Log-likelihood (for theta updates)
    ll = 0.0
    @inbounds for i in 1:n
        eta = log_offset[i]
        for k in 1:p
            eta += X[i,k] * β[k]
        end
        eta = clamp(eta, -20.0, 20.0)
        mu = max(exp(eta), 1e-10)
        ll += logabsgamma(y[i] + theta)[1] - logabsgamma(y[i] + 1.0)[1] -
              logabsgamma(theta)[1] + theta * log(theta / (theta + mu)) +
              y[i] * log(mu / (theta + mu))
    end

    return dev, ll, converged
end

function fitted_mu!(mu_out, β, X, log_offset)
    n, p = size(X)
    @inbounds for i in 1:n
        eta = log_offset[i]
        for k in 1:p
            eta += X[i,k] * β[k]
        end
        mu_out[i] = max(exp(clamp(eta, -20.0, 20.0)), 1e-10)
    end
end

function theta_newton(y, mu, theta; n_steps=5)
    for s in 1:n_steps
        score = 0.0
        info = 0.0
        @inbounds for i in eachindex(y)
            m = mu[i]
            score += digamma(y[i] + theta) - digamma(theta) +
                     log(theta / (theta + m)) + 1.0 - (y[i] + theta) / (theta + m)
            info += -trigamma(y[i] + theta) + trigamma(theta) +
                    1.0/theta - 2.0/(theta + m) + (y[i] + theta)/(theta + m)^2
        end
        info < 1e-10 && break
        delta = score / info
        theta_new = clamp(theta + delta, 0.01, 1e6)
        abs(delta) < 1e-4 * theta && break
        theta = theta_new
    end
    theta
end

# Build a single DataFrame template — only swap out the count column per gene
base_df = DataFrame(
    count = zeros(Int, ns_total),
    construct = categorical(construct_str),
    dose = categorical(dose_str),
    logoffset = log_sf
)

f_null = @formula(count ~ construct + dose)
f_full = @formula(count ~ construct * dose)

println("\nFitting interaction test for $nf genes (GLM.jl + profile theta, threaded)...")
t0 = time()

pvals = ones(nf)
lfc_max = zeros(nf)
thetas = zeros(nf)

Threads.@threads for idx in 1:nf
    j = fi[idx]

    y = Vector{Int}(undef, ns_total)
    @inbounds for i in 1:ns_act
        y[i] = round(Int, K_act[i, j])
    end
    @inbounds for i in 1:ns_ref
        y[ns_act + i] = round(Int, K_ref[i, j])
    end

    maximum(y) < 3 && continue

    # Thread-local DataFrame copy
    df = copy(base_df)
    df.count = y

    # MoM init for theta
    mu_hat = sum(y) / ns_total
    v_hat = sum((Float64(y[i]) - mu_hat)^2 for i in 1:ns_total) / (ns_total - 1)
    theta = v_hat > mu_hat ? mu_hat^2 / (v_hat - mu_hat) : 10.0
    theta = clamp(theta, 0.5, 1000.0)

    try
        # Profile theta on full model
        local fit_f
        for outer in 1:8
            old_theta = theta
            fit_f = glm(f_full, df, NegativeBinomial(theta), LogLink();
                        offset=df.logoffset)
            mu_fitted = fitted(fit_f)
            y_f = Float64.(response(fit_f))
            theta = theta_newton(y_f, mu_fitted, theta)
            abs(theta - old_theta) < 0.01 * old_theta && break
        end

        # Final fit with converged theta
        fit_n = glm(f_null, df, NegativeBinomial(theta), LogLink();
                    offset=df.logoffset)
        fit_f = glm(f_full, df, NegativeBinomial(theta), LogLink();
                    offset=df.logoffset)

        dev = max(deviance(fit_n) - deviance(fit_f), 0.0)
        pvals[idx] = ccdf(Chisq(df_diff), dev)
        thetas[idx] = theta
    catch
        pvals[idx] = 1.0
    end

    # Fold change at max dose
    max_dose_act = findall(doses_act .== maximum(doses_act))
    max_dose_ref = findall(doses_ref .== maximum(doses_ref))
    ctrl_act = findall(doses_act .== 0.0)
    ctrl_ref = findall(doses_ref .== 0.0)

    mean_act_hi = sum(K_act[i,j]/sf_act[i] for i in max_dose_act) / length(max_dose_act)
    mean_ref_hi = sum(K_ref[i,j]/sf_ref[i] for i in max_dose_ref) / length(max_dose_ref)
    mean_act_lo = sum(K_act[i,j]/sf_act[i] for i in ctrl_act) / length(ctrl_act)
    mean_ref_lo = sum(K_ref[i,j]/sf_ref[i] for i in ctrl_ref) / length(ctrl_ref)

    fc_173 = mean_act_hi / max(mean_act_lo, 0.1)
    fc_183 = mean_ref_hi / max(mean_ref_lo, 0.1)
    lfc_max[idx] = log2(max(fc_173, 1e-6)) - log2(max(fc_183, 1e-6))
end

elapsed = time() - t0
@printf("Done in %.1f seconds\n", elapsed)

# ══════════════════════════════════════════════════════════════════════════════
# BH FDR correction
# ══════════════════════════════════════════════════════════════════════════════

function bh_fdr(pvals)
    n = length(pvals)
    order = sortperm(pvals)
    fdr = ones(n)
    for (rank, i) in enumerate(order)
        fdr[i] = pvals[i] * n / rank
    end
    # Monotonize
    rev_order = sortperm(pvals, rev=true)
    running_min = 1.0
    for i in rev_order
        fdr[i] = min(fdr[i], running_min)
        running_min = min(running_min, fdr[i])
    end
    clamp.(fdr, 0.0, 1.0)
end

fdr = bh_fdr(pvals)

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

# CHARM-like: divergent AND 173 goes down relative to 183
charm_like = (lfc_max .< 0)
order = sortperm(pvals)
charm_order = filter(i -> charm_like[i], order)

TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

@printf("\nFDR < 0.05: %d\n", count(fdr .< 0.05))
@printf("FDR < 0.01: %d\n", count(fdr .< 0.01))
@printf("FDR < 0.05 & CHARM-like: %d\n", count((fdr .< 0.05) .& charm_like))

println("\n" * "="^100)
println("TOP CHARM-LIKE HITS (construct × dose interaction, 173 down vs 183)")
@printf("%-5s %-15s %12s %12s %10s %4s\n",
        "Rank", "Gene", "pval", "FDR", "lfc_max", "TP")
println("-"^100)
for (rank, idx) in enumerate(charm_order[1:min(50, length(charm_order))])
    g = gene_names[fi[idx]]
    tp = g in TPS ? "***" : ""
    @printf("%-5d %-15s %12.2e %12.2e %10.3f %4s\n",
            rank, g, pvals[idx], fdr[idx], lfc_max[idx], tp)
end

println("\n" * "="^60)
println("KNOWN TRUE POSITIVES")
for gene in TPS
    gidx = findfirst(==(gene), gene_names)
    isnothing(gidx) && continue
    idx = findfirst(==(gidx), fi)
    isnothing(idx) && continue
    charm_rank = findfirst(==(idx), charm_order)
    rank_str = isnothing(charm_rank) ? "not charm-like" : "$charm_rank/$(length(charm_order))"
    overall_rank = findfirst(==(idx), order)
    @printf("  %-10s  pval=%.2e  FDR=%.4f  lfc=%.3f  rank=%s (overall %d/%d)\n",
            gene, pvals[idx], fdr[idx], lfc_max[idx], rank_str, overall_rank, nf)
end

@printf("\n── Summary ──\n")
@printf("Total genes: %d\n", nf)
@printf("Time: %.1f seconds\n", elapsed)
@printf("FDR < 0.05: %d (%.1f%%)\n", count(fdr .< 0.05), 100*count(fdr .< 0.05)/nf)
