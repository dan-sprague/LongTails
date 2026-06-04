#!/usr/bin/env julia
# CHARM pipeline in Julia — replicates benchmark/charm_pipeline.R
#
# Stage 1: NB GLM 1df template test (LRT) + LFC shrinkage
# Stage 2: Jonckheere-Terpstra monotone trend test
# Stage 3: Hit selection (FDR + coef + JT)
# Stage 4: Per-gene NLS 3PL sigmoid fits + KD@PRNP_EC50

using Printf
using Statistics: mean, var, median
using SpecialFunctions: erfc, logabsgamma, digamma, trigamma
using LinearAlgebra: Diagonal, cholesky, det, I

# Load LongTails for size factors & dispersion estimation
push!(LOAD_PATH, joinpath(@__DIR__, ".."))
using LongTails

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

const Φ(x) = 0.5 * erfc(-x / √2)

# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

t_total = time()

lut = load_lut()
gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
n_genes = length(gene_ids)

ref_construct = "PRNP183"
act_construct = "PRNP173"

ref_nums = sort([n for (n,s) in lut if s.construct == ref_construct])
act_nums = sort([n for (n,s) in lut if s.construct == act_construct])
all_nums = sort([ref_nums; act_nums])

K_ref = build_count_matrix(ref_nums, col_nums, count_cols, lines)
K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)
K_all = build_count_matrix(all_nums, col_nums, count_cols, lines)

doses_ref = Float64[lut[n].moi for n in ref_nums]
doses_act = Float64[lut[n].moi for n in act_nums]
doses_all = Float64[lut[n].moi for n in all_nums]

construct_all = [lut[n].construct == act_construct ? 1.0 : 0.0 for n in all_nums]

ns_act = length(act_nums)
ns_ref = length(ref_nums)
ns_total = ns_act + ns_ref

println("Loaded: $ns_act active, $ns_ref reference, $n_genes genes")

# ══════════════════════════════════════════════════════════════════════════════
# Pre-filtering: mean count >= 10 in active control
# ══════════════════════════════════════════════════════════════════════════════

# DESeq2 filter: rowSums(counts >= 10) >= 6
gene_mask = [count(K_all[i, j] >= 10 for i in 1:ns_total) >= 6 for j in 1:n_genes]
fi = findall(gene_mask)
nf = length(fi)
@printf("Genes passing filter: %d / %d\n", nf, n_genes)

# ══════════════════════════════════════════════════════════════════════════════
# Size factors & dispersions via LongTails
# ══════════════════════════════════════════════════════════════════════════════

println("\n── Computing size factors & dispersions ──")
t0 = time()

K_filt = round.(Int, K_all[:, fi])
sf = estimate_size_factors(K_filt)

# Design matrix: intercept + construct + dose dummies
unique_doses = sort(unique(doses_all))
n_doses = length(unique_doses)
dose_map = Dict(d => i for (i, d) in enumerate(unique_doses))

X_base = zeros(ns_total, 1 + 1 + (n_doses - 1))  # intercept + construct + dose dummies
for i in 1:ns_total
    X_base[i, 1] = 1.0
    X_base[i, 2] = construct_all[i]
    di = dose_map[doses_all[i]]
    if di > 1
        X_base[i, 2 + di - 1] = 1.0
    end
end

# ── PRNP template covariate (needed before dispersion estimation) ─────────

prnp_idx = findfirst(==("PRNP"), gene_names)
prnp_fi = findfirst(==(prnp_idx), fi)  # index into filtered genes

act_mask = construct_all .== 1.0
ref_mask = construct_all .== 0.0

prnp_fc = zeros(n_doses)
for (di, d) in enumerate(unique_doses)
    act_at_d = findall(act_mask .& (doses_all .== d))
    ref_at_d = findall(ref_mask .& (doses_all .== d))
    act_mean = mean(K_filt[i, prnp_fi] / sf[i] for i in act_at_d)
    ref_mean = mean(K_filt[i, prnp_fi] / sf[i] for i in ref_at_d)
    prnp_fc[di] = log2(max(act_mean, 0.5) / max(ref_mean, 0.5))
end

prnp_shape = zeros(ns_total)
for i in 1:ns_total
    if construct_all[i] == 1.0
        di = dose_map[doses_all[i]]
        prnp_shape[i] = prnp_fc[di]
    end
end

# ── Design matrices ──────────────────────────────────────────────────────────
# Null:  ~ construct + dose                    (7 columns)
# Full:  ~ construct + dose + prnp_shape       (8 columns)
# DESeq2 estimates dispersions using the FULL design, then uses those fixed
# dispersions for both full and reduced model fits in the LRT.

X_full = hcat(X_base, prnp_shape)
p_null = size(X_base, 2)
p_full = size(X_full, 2)

@printf("Design: null=%d params, full=%d params (1df test)\n", p_null, p_full)
@printf("PRNP template: %s\n", join([@sprintf("%.3f", f) for f in prnp_fc], ", "))

# ── Dispersion estimation using FULL design (matching DESeq2) ────────────────
# DESeq2 calls estimateDispersions with the full model design matrix.

disp_result = estimate_dispersions(Float64.(K_filt), X_full, sf)
disp_vec = disp_result.α_final
@printf("Dispersions (full design, %d params): a0=%.4f, a1=%.4f, σ²_prior=%.4f (%.1fs)\n",
        p_full, disp_result.a0, disp_result.a1, disp_result.σ²_prior, time() - t0)

# Compare with R dispersions for sanity check
disp_r = load_dispersions()
# Save Julia dispersions for comparison with R
open("benchmark/julia_dispersions.csv", "w") do io
    println(io, "gene_id,alpha_mle,alpha_map,alpha_final,baseMean")
    for (idx, gi) in enumerate(fi)
        @printf(io, "%s,%.8e,%.8e,%.8e,%.4f\n",
                gene_ids[gi], disp_result.α_mle[idx],
                disp_result.α_map[idx], disp_vec[idx],
                disp_result.baseMeans[idx])
    end
end
println("  Saved julia_dispersions.csv for comparison")

# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: PRNP template test (1df LRT)
# ══════════════════════════════════════════════════════════════════════════════

println("\n── Stage 1: PRNP template test ──")
t0 = time()

# NB GLM via IRLS with FIXED dispersion (DESeq2 approach).
# Returns: deviance, fitted β, log-likelihood
function nb_glm_fit(X, y, log_offset, theta; n_iter=25)
    n, p = size(X)
    β = zeros(p)
    β[1] = log(max(mean(y ./ exp.(log_offset)), 1.0))

    for iter in 1:n_iter
        XtWX = zeros(p, p)
        XtWz = zeros(p)
        @inbounds for i in 1:n
            eta = log_offset[i]
            for k in 1:p; eta += X[i,k] * β[k]; end
            eta = clamp(eta, -20.0, 20.0)
            mu = max(exp(eta), 1e-10)

            w = theta * mu / (theta + mu)
            z_i = (y[i] - mu) / mu
            z_full = eta - log_offset[i] + z_i  # = Xβ + working residual

            for a in 1:p
                XtWz[a] += w * X[i,a] * z_full
                for b in a:p
                    XtWX[a,b] += w * X[i,a] * X[i,b]
                end
            end
        end
        @inbounds for a in 1:p
            XtWX[a,a] += 1e-8
            for b in a+1:p; XtWX[b,a] = XtWX[a,b]; end
        end

        β_new = try; XtWX \ XtWz; catch; break; end
        any(!isfinite, β_new) && break
        maxdiff = maximum(abs.(β_new .- β))
        β .= β_new
        maxdiff < 1e-8 && break
    end

    # NB deviance: 2 * Σ [y*log(y/μ) - (y+θ)*log((y+θ)/(μ+θ))]
    dev = 0.0
    ll = 0.0
    @inbounds for i in 1:n
        eta = log_offset[i]
        for k in 1:size(X, 2); eta += X[i,k] * β[k]; end
        eta = clamp(eta, -20.0, 20.0)
        mu = max(exp(eta), 1e-10)
        yi = y[i]

        # Deviance contribution
        if yi > 0; dev += 2.0 * yi * log(yi / mu); end
        dev += 2.0 * (yi + theta) * log((mu + theta) / (yi + theta))

        # Log-likelihood (for reference)
        ll += logabsgamma(yi + theta)[1] - logabsgamma(yi + 1.0)[1] -
              logabsgamma(theta)[1] + theta * log(theta / (theta + mu)) +
              yi * log(mu / (theta + mu))
    end
    return dev, β, ll
end

log_sf = log.(sf)

# Fit all genes: fixed dispersion, deviance LRT
pvals = ones(nf)
coefs_mle = zeros(nf)

Threads.@threads for idx in 1:nf
    y = Float64[K_filt[i, idx] for i in 1:ns_total]
    maximum(y) < 3 && continue

    # Fixed dispersion from estimate_dispersions; theta = 1/alpha
    alpha = disp_vec[idx]
    theta = clamp(1.0 / alpha, 0.01, 1e6)

    try
        dev_null, _, _ = nb_glm_fit(X_base, y, log_sf, theta)
        dev_full, β_full, _ = nb_glm_fit(X_full, y, log_sf, theta)

        lrt = max(dev_null - dev_full, 0.0)
        pvals[idx] = lrt > 0 ? erfc(sqrt(lrt / 2.0)) : 1.0
        coefs_mle[idx] = β_full[end] / log(2)  # convert to log2 FC (DESeq2 convention)
    catch
        pvals[idx] = 1.0
    end
end

@printf("Template test done (%.1fs)\n", time() - t0)

# ── LFC shrinkage (normal prior, empirical Bayes) ──
# Approximate ashr: shrink MLE toward zero using adaptive normal prior
# Estimate prior variance from the data (method of moments on z-scores)
se_est = abs.(coefs_mle) ./ max.(sqrt.(max.(-2.0 .* log.(pvals), 0.0)), 1e-10)
se_est[.!isfinite.(se_est)] .= 1.0
se_est[se_est .< 1e-8] .= median(se_est[se_est .> 1e-8])

# Empirical Bayes: σ²_prior = max(var(MLE) - median(SE²), 0)
σ²_prior_lfc = max(var(coefs_mle[isfinite.(coefs_mle)]) - median(se_est.^2), 0.01)

# Posterior mean: shrunk = MLE × σ²_prior / (σ²_prior + SE²)
coefs_shrunk = coefs_mle .* σ²_prior_lfc ./ (σ²_prior_lfc .+ se_est.^2)

@printf("LFC shrinkage: σ²_prior=%.4f\n", σ²_prior_lfc)

# ── BH FDR ──
function bh_fdr(pvals)
    n = length(pvals)
    order = sortperm(pvals)
    fdr = ones(n)
    for (rank, i) in enumerate(order)
        fdr[i] = pvals[i] * n / rank
    end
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
# Stage 2: Jonckheere-Terpstra monotone trend test
# ══════════════════════════════════════════════════════════════════════════════

println("\n── Stage 2: Jonckheere-Terpstra test ──")
t0 = time()

# Active construct samples in K_filt
act_sample_idx = findall(act_mask)
act_doses_sorted = doses_all[act_sample_idx]
dose_groups = [findall(act_doses_sorted .== d) for d in unique_doses]
nk = [length(g) for g in dose_groups]
N_jt = sum(nk)
E_J = (N_jt^2 - sum(nk.^2)) / 4
Var_J = (N_jt^2 * (2*N_jt + 3) - sum(nk.^2 .* (2 .* nk .+ 3))) / 72

function jt_z_score(y_act)
    J = 0.0
    for i in 1:(n_doses-1)
        for j in (i+1):n_doses
            for a in dose_groups[i]
                ya = y_act[a]
                for b in dose_groups[j]
                    yb = y_act[b]
                    if ya > yb
                        J += 1.0
                    elseif ya == yb
                        J += 0.5
                    end
                end
            end
        end
    end
    return (J - E_J) / sqrt(Var_J)
end

jt_z = zeros(nf)
Threads.@threads for idx in 1:nf
    y_act = Float64[K_filt[i, idx] / sf[i] for i in act_sample_idx]
    maximum(y_act) < 1 && continue
    jt_z[idx] = jt_z_score(y_act)
end

# One-sided p-values
jt_pvals_dec = [1.0 - Φ(z) for z in jt_z]   # H1: decreasing
jt_pvals_inc = [Φ(z) for z in jt_z]           # H1: increasing

jt_fdr_dec = bh_fdr(jt_pvals_dec)
jt_fdr_inc = bh_fdr(jt_pvals_inc)

@printf("JT test done (%.1fs)\n", time() - t0)
@printf("  Monotone decrease FDR<0.05: %d\n", count(jt_fdr_dec .< 0.05))
@printf("  Monotone increase FDR<0.05: %d\n", count(jt_fdr_inc .< 0.05))

# ══════════════════════════════════════════════════════════════════════════════
# Stage 3: Results & hit selection
# ══════════════════════════════════════════════════════════════════════════════

println("\n── Stage 3: Results ──")

# Sort by p-value
order = sortperm(pvals)
TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

# Primary: positive coef (knockdown)
primary_order = filter(i -> coefs_shrunk[i] > 0, order)

println()
println("="^120)
println("PRIMARY OFF-TARGETS (knockdown, shrunk coef > 0)")
@printf("%-5s %-15s %8s %8s %12s %10s %10s %10s %4s\n",
        "Rank", "Gene", "MLE", "shrunk", "pvalue", "FDR", "JT pval", "JT FDR", "TP")
println("-"^120)

for (rank, idx) in enumerate(primary_order[1:min(50, length(primary_order))])
    g = gene_names[fi[idx]]
    tp = g in TPS ? "***" : ""
    @printf("%-5d %-15s %8.4f %8.4f %12.2e %10.2e %10.2e %10.2e %4s\n",
            rank, g, coefs_mle[idx], coefs_shrunk[idx], pvals[idx], fdr[idx],
            jt_pvals_dec[idx], jt_fdr_dec[idx], tp)
end

# Secondary: negative coef (upregulation)
secondary_order = filter(i -> coefs_shrunk[i] < -0.05, order)

println()
println("="^120)
println("SECONDARY OFF-TARGETS (upregulation, shrunk coef < -0.05)")
@printf("%-5s %-15s %8s %8s %12s %10s %10s %10s\n",
        "Rank", "Gene", "MLE", "shrunk", "pvalue", "FDR", "JT pval", "JT FDR")
println("-"^120)

for (rank, idx) in enumerate(secondary_order[1:min(30, length(secondary_order))])
    g = gene_names[fi[idx]]
    @printf("%-5d %-15s %8.4f %8.4f %12.2e %10.2e %10.2e %10.2e\n",
            rank, g, coefs_mle[idx], coefs_shrunk[idx], pvals[idx], fdr[idx],
            jt_pvals_inc[idx], jt_fdr_inc[idx])
end

# Known TPs
println("\nKNOWN TRUE POSITIVES:")
for gene in TPS
    gidx = findfirst(==(gene), gene_names)
    isnothing(gidx) && continue
    idx = findfirst(==(gidx), fi)
    isnothing(idx) && continue
    rank = findfirst(==(idx), primary_order)
    @printf("  %-10s MLE=%.4f shrunk=%.4f FDR=%.2e JT_FDR_dec=%.2e rank=%d\n",
            gene, coefs_mle[idx], coefs_shrunk[idx], fdr[idx], jt_fdr_dec[idx],
            isnothing(rank) ? -1 : rank)
end

# Hit selection
charm_hits_idx = filter(idx -> fdr[idx] < 0.05 && coefs_shrunk[idx] > 0.1 &&
                                jt_fdr_dec[idx] < 0.05 &&
                                gene_names[fi[idx]] != "PRNP", 1:nf)
secondary_hits_idx = filter(idx -> fdr[idx] < 0.05 && coefs_shrunk[idx] < -0.05 &&
                                    jt_fdr_inc[idx] < 0.05, 1:nf)

n_fdr_pos = count(idx -> fdr[idx] < 0.05 && coefs_shrunk[idx] > 0.1 &&
                          gene_names[fi[idx]] != "PRNP", 1:nf)

println("\n── Hit selection ──")
@printf("  Primary: FDR<0.05 + coef>0.1: %d → + JT dec FDR<0.05: %d\n",
        n_fdr_pos, length(charm_hits_idx))
@printf("  Secondary: %d\n", length(secondary_hits_idx))

# ══════════════════════════════════════════════════════════════════════════════
# Stage 4: NLS 3PL sigmoid fits + KD@PRNP_EC50
# ══════════════════════════════════════════════════════════════════════════════

println("\n── Stage 4: NLS 3PL sigmoid fits ──")
t0 = time()

# NLS via Gauss-Newton: frac = 1 + emax / (1 + exp(-(logdose - logec50)))
function fit_nls_3pl(logdoses, frac; start_emax=-0.5, start_logec50=13.0, maxiter=200)
    emax = start_emax
    logec50 = start_logec50
    n = length(logdoses)

    function sse(e, l)
        s = 0.0
        for i in 1:n
            sig = 1.0 / (1.0 + exp(-(logdoses[i] - l)))
            pred = 1.0 + e * sig
            s += (frac[i] - pred)^2
        end
        s
    end

    best_sse = sse(emax, logec50)

    for iter in 1:maxiter
        r = zeros(n)
        J = zeros(n, 2)
        for i in 1:n
            s = 1.0 / (1.0 + exp(-(logdoses[i] - logec50)))
            pred = 1.0 + emax * s
            r[i] = frac[i] - pred
            J[i, 1] = -s
            J[i, 2] = emax * s * (1.0 - s)
        end

        JtJ = J' * J
        JtJ[1,1] += 1e-6; JtJ[2,2] += 1e-6  # LM damping
        Jtr = J' * r
        δ = JtJ \ Jtr

        # Backtracking line search
        step = 1.0
        for _ in 1:20
            e_new = emax + step * δ[1]
            l_new = clamp(logec50 + step * δ[2], 5.0, 20.0)
            new_sse = sse(e_new, l_new)
            if new_sse < best_sse
                emax = e_new
                logec50 = l_new
                best_sse = new_sse
                break
            end
            step *= 0.5
        end

        maximum(abs.(δ) .* step) < 1e-8 && break
    end

    return emax, logec50
end

# Compute dose-level means for a gene (ref-normalized and raw active)
function gene_dose_profile(gene_fi_idx)
    frac_norm = zeros(n_doses)
    frac_act = zeros(n_doses)

    for (di, d) in enumerate(unique_doses)
        act_at_d = findall(act_mask .& (doses_all .== d))
        ref_at_d = findall(ref_mask .& (doses_all .== d))
        act_mean = mean(K_filt[i, gene_fi_idx] / sf[i] for i in act_at_d)
        ref_mean = max(mean(K_filt[i, gene_fi_idx] / sf[i] for i in ref_at_d), 0.5)
        frac_norm[di] = act_mean / ref_mean
        frac_act[di] = act_mean
    end

    # Normalize to baseline
    frac_norm ./= max(frac_norm[1], 1e-10)
    frac_act ./= max(frac_act[1], 1e-10)

    return frac_norm, frac_act
end

logdoses = log2.(unique_doses .+ 1)

# Fit PRNP first to get EC50
prnp_norm, prnp_act = gene_dose_profile(prnp_fi)

# Smart start: emax ≈ min(frac) - 1, logec50 ≈ dose where frac ≈ midpoint
prnp_start_emax = minimum(prnp_norm) - 1.0
mid = (1.0 + minimum(prnp_norm)) / 2.0
mid_idx = argmin(abs.(prnp_norm .- mid))
prnp_start_logec50 = logdoses[mid_idx]

@printf("PRNP profile: %s\n", join([@sprintf("%.3f", f) for f in prnp_norm], ", "))
@printf("NLS start: emax=%.3f, logec50=%.2f\n", prnp_start_emax, prnp_start_logec50)

prnp_emax, prnp_logec50 = fit_nls_3pl(logdoses, prnp_norm;
    start_emax=prnp_start_emax, start_logec50=prnp_start_logec50)
prnp_ec50_moi = 2^prnp_logec50 - 1

sigmoid_at(emax, logec50, ld) = 1.0 + emax / (1.0 + exp(-(ld - logec50)))

@printf("PRNP NLS: emax=%.3f (%.1f%% KD), EC50=%.0f MOI\n",
        prnp_emax, -prnp_emax * 100, prnp_ec50_moi)

# All hits including PRNP
all_hit_idx = [prnp_fi; charm_hits_idx; secondary_hits_idx]

println()
@printf("%-15s %8s %10s %8s %12s %4s\n",
        "Gene", "emax", "EC50 (MOI)", "max KD", "KD@PRNP_EC50", "TP")
println("-"^70)

kd_at_ec50_primary = Float64[]

for idx in all_hit_idx
    g = gene_names[fi[idx]]
    frac_norm, _ = gene_dose_profile(idx)
    # Smart start from data
    if coefs_shrunk[idx] >= 0
        start_e = minimum(frac_norm) - 1.0
    else
        start_e = maximum(frac_norm) - 1.0
    end
    mid_val = (1.0 + (1.0 + start_e)) / 2.0
    mid_i = argmin(abs.(frac_norm .- mid_val))
    start_l = logdoses[mid_i]
    emax, logec50 = fit_nls_3pl(logdoses, frac_norm; start_emax=start_e, start_logec50=start_l)
    ec50_moi = 2^logec50 - 1
    pct_kd = -emax * 100
    frac_at_prnp = sigmoid_at(emax, logec50, prnp_logec50)
    kd_at_prnp = (1.0 - frac_at_prnp) * 100

    tp = g in TPS ? "***" : ""
    @printf("%-15s %8.3f %10.0f %7.1f%% %11.1f%% %4s\n",
            g, emax, ec50_moi, pct_kd, kd_at_prnp, tp)

    if idx in charm_hits_idx
        push!(kd_at_ec50_primary, kd_at_prnp)
    end
end

@printf("\n── Off-target KD at PRNP EC50 (%.0f MOI) ──\n", prnp_ec50_moi)
@printf("  PRNP:              %5.1f%% KD\n",
        (1.0 - sigmoid_at(prnp_emax, prnp_logec50, prnp_logec50)) * 100)
if !isempty(kd_at_ec50_primary)
    @printf("  Off-target median: %5.1f%% KD\n", median(kd_at_ec50_primary))
    @printf("  Off-target max:    %5.1f%% KD\n", maximum(kd_at_ec50_primary))
    @printf("  Off-target mean:   %5.1f%% KD\n", mean(kd_at_ec50_primary))
    @printf("  Genes >10%% KD:     %d / %d\n",
            count(x -> x > 10, kd_at_ec50_primary), length(kd_at_ec50_primary))
    @printf("  Genes >20%% KD:     %d / %d\n",
            count(x -> x > 20, kd_at_ec50_primary), length(kd_at_ec50_primary))
end

@printf("\nNLS fits done (%.1fs)\n", time() - t0)

# ══════════════════════════════════════════════════════════════════════════════
# Final summary
# ══════════════════════════════════════════════════════════════════════════════

elapsed_total = time() - t_total

println("\n" * "="^60)
println("FINAL SUMMARY")
@printf("Stage 1: %d genes tested, %d at FDR<0.05\n",
        nf, count(fdr .< 0.05))
@printf("Stage 2: %d monotone decrease, %d monotone increase (JT FDR<0.05)\n",
        count(jt_fdr_dec .< 0.05), count(jt_fdr_inc .< 0.05))
@printf("Stage 3: %d primary hits (knockdown), %d secondary hits (upregulation)\n",
        length(charm_hits_idx), length(secondary_hits_idx))
@printf("Stage 4: NLS 3PL fits on %d genes\n", length(all_hit_idx))
@printf("\nTotal time: %.1f seconds (%d threads)\n", elapsed_total, Threads.nthreads())
