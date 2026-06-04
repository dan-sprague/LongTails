#!/usr/bin/env julia
# Three-component spike-and-slab: Null / AAV / CHARM
#
# Per gene, fit 3PL (hill=1) independently on PRNP173 and PRNP183.
# Each against its own dose-0 baseline.
#
# Three classes:
#   Null:  linear in both constructs
#   AAV:   sigmoid in PRNP183 (shared AAV toxicity, no CHARM-specific effect)
#   CHARM: PRNP173 sigmoid has additional knockdown beyond AAV prediction
#
# CHARM evidence = sigmoid fit in 173 is significantly more negative than
# what the 183 sigmoid alone would predict. Measured by the contrast
# emax_173 - emax_183 (negative = CHARM knockdown on top of AAV).
#
# EM learns π_null, π_aav, π_charm and slab hyperparameters.

using Printf
using Statistics: median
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
ld_act = log2.(doses_act .+ 1.0)
ld_ref = log2.(doses_ref .+ 1.0)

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

# Baselines: dose-0 mean within each construct
act_ctrl_idx = findall(doses_act .== 0.0)
ref_ctrl_idx = findall(doses_ref .== 0.0)

function baseline_for_gene(K, sf, ctrl_idx, n_samples, j)
    bm = max(sum(K[i, j] / sf[i] for i in ctrl_idx) / length(ctrl_idx), 0.1)
    fill(log(bm), n_samples)
end

ns_all = size(K_act, 1) + size(K_ref, 1)
K_all = vcat(K_act, K_ref)
sf_all = compute_sf(K_all)
baseMeans = Float64[sum(K_all[i,j]/sf_all[i] for i in 1:ns_all)/ns_all for j in 1:n_genes]

ctrl_mean = Float64[sum(K_act[i,j] for i in act_ctrl_idx)/length(act_ctrl_idx) for j in 1:n_genes]
gene_mask = ctrl_mean .>= 10.0
fi = findall(gene_mask)
nf = length(fi)
println("Genes passing filter: $nf / $n_genes")

# ══════════════════════════════════════════════════════════════════════════════
# NegBin log-likelihood
# ══════════════════════════════════════════════════════════════════════════════

function loggamma_stirling(x)
    x <= 0 && return 0.0
    x < 7 && return loggamma_stirling(x + 1) - log(x)
    0.5*log(2π/x) + x*(log(x + 1/(12x - 1/10x)) - 1)
end

function nb_logpmf(k, mu, phi)
    mu = max(mu, 1e-10)
    r = phi
    p = r / (r + mu)
    loggamma_stirling(k + r) - loggamma_stirling(k + 1) - loggamma_stirling(r) +
        r * log(p) + k * log1p(-p)
end

# ══════════════════════════════════════════════════════════════════════════════
# Linear fit (IRLS)
# ══════════════════════════════════════════════════════════════════════════════

function fit_linear(counts, log_ref, log_doses, sf, phi; n_iter=25)
    ns = length(counts)
    β = Float64[0.0, 0.0]
    log_offset = Float64[log_ref[i] + log(sf[i]) for i in 1:ns]

    for iter in 1:n_iter
        xwx = zeros(2, 2); xwz = zeros(2)
        for i in 1:ns
            η = log_offset[i] + β[1] + β[2] * log_doses[i]
            mu = max(exp(η), 1e-10)
            w = phi * mu / (phi + mu)
            z = β[1] + β[2] * log_doses[i] + (counts[i] - mu) / mu
            xwx[1,1] += w; xwx[1,2] += w * log_doses[i]
            xwx[2,1] += w * log_doses[i]; xwx[2,2] += w * log_doses[i]^2
            xwz[1] += w * z; xwz[2] += w * log_doses[i] * z
        end
        det_xwx = xwx[1,1]*xwx[2,2] - xwx[1,2]*xwx[2,1]
        abs(det_xwx) < 1e-20 && break
        inv_det = 1.0 / det_xwx
        β_new = Float64[inv_det*(xwx[2,2]*xwz[1] - xwx[1,2]*xwz[2]),
                        inv_det*(-xwx[2,1]*xwz[1] + xwx[1,1]*xwz[2])]
        maxdiff = max(abs(β_new[1] - β[1]), abs(β_new[2] - β[2]))
        β .= β_new
        maxdiff < 1e-8 && break
    end

    ll = 0.0
    for i in 1:ns
        η = log_offset[i] + β[1] + β[2] * log_doses[i]
        ll += nb_logpmf(counts[i], max(exp(η), 1e-10), phi)
    end
    return β, ll
end

# ══════════════════════════════════════════════════════════════════════════════
# 3PL sigmoid fit (Adam)
# ══════════════════════════════════════════════════════════════════════════════

function fit_3pl(counts, log_ref, log_doses, sf, phi; n_iter=300, lr=0.02)
    x = Float64[0.0, -0.3, median(log_doses)]
    ns = length(counts)
    m = zeros(3); v = zeros(3); g = zeros(3)
    best_x = copy(x); best_ll = -Inf

    for t in 1:n_iter
        g .= 0.0; ll = 0.0
        for i in 1:ns
            frac = 1.0 / (1.0 + exp(-(log_doses[i] - x[3])))
            log_mu = log_ref[i] + x[1] + x[2] * frac
            mu = max(exp(log_mu) * sf[i], 1e-10)
            ll += nb_logpmf(counts[i], mu, phi)
            r_nb = phi * (counts[i] - mu) / (phi + mu)
            dfrac = frac * (1.0 - frac)
            g[1] -= r_nb; g[2] -= r_nb * frac; g[3] += r_nb * x[2] * dfrac
        end
        g[1] += x[1]; g[2] += x[2] / 2.25
        g[3] += (x[3] - median(log_doses)) / 25.0
        ll += -0.5*x[1]^2 - 0.5*(x[2]/1.5)^2 - 0.5*((x[3]-median(log_doses))/5.0)^2
        m .= 0.9 .* m .+ 0.1 .* g; v .= 0.999 .* v .+ 0.001 .* g.^2
        mh = m ./ (1 - 0.9^t); vh = v ./ (1 - 0.999^t)
        x .-= lr .* mh ./ (sqrt.(vh) .+ 1e-8)
        x[3] = clamp(x[3], 0.0, 20.0)
        ll > best_ll && (best_ll = ll; best_x .= x)
    end
    return best_x, best_ll
end

# ══════════════════════════════════════════════════════════════════════════════
# Fit both constructs independently
# ══════════════════════════════════════════════════════════════════════════════

ns_act_n = length(ld_act)
ns_ref_n = length(ld_ref)
log_n_act = log(ns_act_n)
log_n_ref = log(ns_ref_n)

println("\nFitting both constructs ($nf genes)...")

# PRNP173 fits
emaxs_173    = zeros(nf)
logec50s_173 = zeros(nf)
ll_sig_173   = zeros(nf)
ll_lin_173   = zeros(nf)

# PRNP183 fits
emaxs_183    = zeros(nf)
logec50s_183 = zeros(nf)
ll_sig_183   = zeros(nf)
ll_lin_183   = zeros(nf)

Threads.@threads for idx in 1:nf
    j = fi[idx]
    phi_j = 1.0 / get(disp_map, gene_ids[j], 4.0/max(baseMeans[j],1) + 0.1)

    # PRNP173
    c173 = Float64.(K_act[:, j])
    b173 = baseline_for_gene(K_act, sf_act, act_ctrl_idx, ns_act_n, j)
    _, ll_l = fit_linear(c173, b173, ld_act, sf_act, phi_j)
    ll_lin_173[idx] = ll_l
    θ, ll_s = fit_3pl(c173, b173, ld_act, sf_act, phi_j)
    emaxs_173[idx] = θ[2]; logec50s_173[idx] = θ[3]; ll_sig_173[idx] = ll_s

    # PRNP183
    c183 = Float64.(K_ref[:, j])
    b183 = baseline_for_gene(K_ref, sf_ref, ref_ctrl_idx, ns_ref_n, j)
    _, ll_l2 = fit_linear(c183, b183, ld_ref, sf_ref, phi_j)
    ll_lin_183[idx] = ll_l2
    θ2, ll_s2 = fit_3pl(c183, b183, ld_ref, sf_ref, phi_j)
    emaxs_183[idx] = θ2[2]; logec50s_183[idx] = θ2[3]; ll_sig_183[idx] = ll_s2
end

# BIC-approximated log marginal likelihoods per construct
bic_lin_173 = ll_lin_173 .- log_n_act          # 2 params
bic_sig_173 = ll_sig_173 .- 1.5 .* log_n_act  # 3 params
bic_lin_183 = ll_lin_183 .- log_n_ref
bic_sig_183 = ll_sig_183 .- 1.5 .* log_n_ref

# Contrast: CHARM-specific knockdown
contrast = emaxs_173 .- emaxs_183  # negative = CHARM knocking down beyond AAV

# ══════════════════════════════════════════════════════════════════════════════
# PRNP anchor
# ══════════════════════════════════════════════════════════════════════════════

prnp_gidx = findfirst(==("PRNP"), gene_names)
prnp_idx  = findfirst(==(prnp_gidx), fi)

@printf("\nPRNP anchor:\n")
@printf("  173: emax=%.3f, logEC50=%.2f (EC50≈%.0f)\n",
        emaxs_173[prnp_idx], logec50s_173[prnp_idx], 2^logec50s_173[prnp_idx]-1)
@printf("  183: emax=%.3f, logEC50=%.2f (EC50≈%.0f)\n",
        emaxs_183[prnp_idx], logec50s_183[prnp_idx], 2^logec50s_183[prnp_idx]-1)
@printf("  Contrast (173-183): %.3f\n", contrast[prnp_idx])

# ══════════════════════════════════════════════════════════════════════════════
# Three-component EM
#
# Class log-marginal likelihoods:
#
#   Null: linear in 173 + linear in 183
#     log P(D|null) = bic_lin_173 + bic_lin_183
#
#   AAV: sigmoid in 183 (AAV effect), linear or sigmoid in 173 (same AAV)
#     log P(D|AAV) = max(bic_lin_173, bic_sig_173) + bic_sig_183
#                    + N(ec50_183; μ_ec50_aav, σ_ec50_aav²)
#
#   CHARM: sigmoid in 173 with contrast prior centered on PRNP
#     log P(D|CHARM) = bic_sig_173 + max(bic_lin_183, bic_sig_183)
#                      + N(contrast; μ_contrast, σ_contrast²)
#                      + N(ec50_173; μ_ec50_charm, σ_ec50_charm²)
#
# ══════════════════════════════════════════════════════════════════════════════

# Null log-marginals
lml_null = bic_lin_173 .+ bic_lin_183

pips_charm = zeros(nf)
pips_aav   = zeros(nf)

function run_em!(pips_charm, pips_aav, nf;
                 n_em=15)
    # Initialize CHARM slab from PRNP
    μ_contrast = contrast[prnp_idx]
    σ_contrast = 1.0
    μ_ec50_charm = logec50s_173[prnp_idx]
    σ_ec50_charm = 2.0

    # Initialize AAV slab (broad)
    μ_ec50_aav = median(logec50s_183)
    σ_ec50_aav = 3.0

    π_null  = 0.90
    π_aav   = 0.05
    π_charm = 0.05

    println("\n── EM iterations ──")

    for em in 1:n_em
        # E-step
        for i in 1:nf
            # Null
            lw_null = log(π_null) + lml_null[i]

            # AAV: sigmoid in 183 + prior on ec50_183
            lp_aav = -0.5*((logec50s_183[i] - μ_ec50_aav)/σ_ec50_aav)^2 -
                     log(σ_ec50_aav) - 0.5*log(2π)
            lml_aav_i = max(bic_lin_173[i], bic_sig_173[i]) + bic_sig_183[i] + lp_aav
            lw_aav = log(π_aav) + lml_aav_i

            # CHARM: sigmoid in 173 + prior on contrast and ec50_173
            lp_charm = -0.5*((contrast[i] - μ_contrast)/σ_contrast)^2 -
                       log(σ_contrast) - 0.5*log(2π) +
                       -0.5*((logec50s_173[i] - μ_ec50_charm)/σ_ec50_charm)^2 -
                       log(σ_ec50_charm) - 0.5*log(2π)
            lml_charm_i = bic_sig_173[i] + max(bic_lin_183[i], bic_sig_183[i]) + lp_charm
            lw_charm = log(π_charm) + lml_charm_i

            mx = max(lw_null, lw_aav, lw_charm)
            denom = exp(lw_null - mx) + exp(lw_aav - mx) + exp(lw_charm - mx)
            pips_aav[i]   = exp(lw_aav - mx) / denom
            pips_charm[i] = exp(lw_charm - mx) / denom
        end

        # M-step
        total_charm = sum(pips_charm)
        total_aav   = sum(pips_aav)
        total_null  = nf - total_charm - total_aav

        π_null  = clamp(total_null / nf, 1e-6, 1.0 - 2e-6)
        π_aav   = clamp(total_aav / nf, 1e-6, 1.0 - 2e-6)
        π_charm = clamp(total_charm / nf, 1e-6, 1.0 - 2e-6)
        # Renormalize
        s = π_null + π_aav + π_charm
        π_null /= s; π_aav /= s; π_charm /= s

        # Update CHARM slab (μ fixed to PRNP, learn σ)
        σ_contrast_new = sqrt(sum(pips_charm[i] * (contrast[i] - μ_contrast)^2 for i in 1:nf) / max(total_charm, 1e-10))
        σ_ec50_charm_new = sqrt(sum(pips_charm[i] * (logec50s_173[i] - μ_ec50_charm)^2 for i in 1:nf) / max(total_charm, 1e-10))
        σ_contrast = clamp(σ_contrast_new, 0.3, 5.0)
        σ_ec50_charm = clamp(σ_ec50_charm_new, 0.5, 5.0)

        # Update AAV slab (learn μ and σ)
        μ_ec50_aav_new = sum(pips_aav[i] * logec50s_183[i] for i in 1:nf) / max(total_aav, 1e-10)
        σ_ec50_aav_new = sqrt(sum(pips_aav[i] * (logec50s_183[i] - μ_ec50_aav_new)^2 for i in 1:nf) / max(total_aav, 1e-10))
        μ_ec50_aav = μ_ec50_aav_new
        σ_ec50_aav = clamp(σ_ec50_aav_new, 0.5, 5.0)

        n_charm = count(>(0.5), pips_charm)
        n_aav = count(>(0.5), pips_aav)
        @printf("  EM %2d: π_n=%.4f π_a=%.4f π_c=%.5f | σ_con=%.2f σ_ec=%.2f | AAV>0.5:%d CHARM>0.5:%d\n",
                em, π_null, π_aav, π_charm, σ_contrast, σ_ec50_charm, n_aav, n_charm)
    end

    return π_null, π_aav, π_charm, μ_contrast, σ_contrast, μ_ec50_charm, σ_ec50_charm, μ_ec50_aav, σ_ec50_aav
end

π_null, π_aav, π_charm, μ_con, σ_con, μ_ec, σ_ec, μ_ea, σ_ea =
    run_em!(pips_charm, pips_aav, nf)

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

order_charm = sortperm(pips_charm, rev=true)
TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

println("\n" * "="^130)
println("TOP CHARM HITS")
@printf("%-5s %-15s %8s %8s %8s %8s %9s %8s %8s %4s\n",
        "Rank", "Gene", "emax173", "emax183", "contras", "ec50_173", "EC50(MOI)",
        "PIP_chrm", "PIP_aav", "TP")
println("-"^130)
for (rank, idx) in enumerate(order_charm[1:min(50, nf)])
    g = gene_names[fi[idx]]
    tp = g in TPS ? "***" : ""
    @printf("%-5d %-15s %8.3f %8.3f %8.3f %8.2f %9.0f %8.4f %8.4f %4s\n",
            rank, g, emaxs_173[idx], emaxs_183[idx], contrast[idx],
            logec50s_173[idx], 2^logec50s_173[idx]-1,
            pips_charm[idx], pips_aav[idx], tp)
    pips_charm[idx] < 0.01 && rank > 30 && break
end

# Top AAV
order_aav = sortperm(pips_aav, rev=true)
println("\n" * "="^100)
println("TOP AAV HITS")
@printf("%-5s %-15s %8s %8s %8s %9s %8s\n",
        "Rank", "Gene", "emax183", "ec50_183", "emax173", "EC50(MOI)", "PIP_aav")
println("-"^100)
for (rank, idx) in enumerate(order_aav[1:min(20, nf)])
    g = gene_names[fi[idx]]
    @printf("%-5d %-15s %8.3f %8.2f %8.3f %9.0f %8.4f\n",
            rank, g, emaxs_183[idx], logec50s_183[idx],
            emaxs_173[idx], 2^logec50s_183[idx]-1, pips_aav[idx])
end

# TPs
println("\n" * "="^60)
println("KNOWN TRUE POSITIVES")
for gene in TPS
    gidx = findfirst(==(gene), gene_names)
    isnothing(gidx) && continue
    idx = findfirst(==(gidx), fi)
    isnothing(idx) && continue
    rank = findfirst(==(idx), order_charm)
    @printf("  %-10s e173=%.3f e183=%.3f con=%.3f  PIP_charm=%.4f PIP_aav=%.4f  rank=%d/%d\n",
            gene, emaxs_173[idx], emaxs_183[idx], contrast[idx],
            pips_charm[idx], pips_aav[idx], rank, nf)
end

# Per-dose for top 10 CHARM
println("\n" * "="^130)
println("PER-DOSE DIAGNOSTIC: TOP 10 CHARM")
println("="^130)

dose_levels = [0.0, 500.0, 2000.0, 8000.0, 32000.0, 128000.0]

for (rank, idx) in enumerate(order_charm[1:min(10, nf)])
    j = fi[idx]
    g = gene_names[j]

    @printf("\n── Rank %d: %s  (contrast=%.3f, PIP=%.4f) ──\n",
            rank, g, contrast[idx], pips_charm[idx])
    @printf("  %8s  %12s  %12s  %10s  %12s\n",
            "MOI", "mean_173", "mean_183", "FC_173/183", "FC_vs_dose0")
    @printf("  %s\n", "-"^60)

    d0_act = doses_act .== 0.0
    m0 = sum(K_act[i,j]/sf_act[i] for i in findall(d0_act)) / count(d0_act)

    for d in dose_levels
        ma_mk = doses_act .== d; mr_mk = doses_ref .== d
        ma = sum(K_act[i,j]/sf_act[i] for i in findall(ma_mk)) / count(ma_mk)
        mr = sum(K_ref[i,j]/sf_ref[i] for i in findall(mr_mk)) / count(mr_mk)
        @printf("  %8.0f  %12.2f  %12.2f  %10.3f  %12.3f\n",
                d, ma, mr, mr > 0 ? ma/mr : NaN, m0 > 0 ? ma/m0 : NaN)
    end
end

println("\n── Summary ──")
@printf("Total genes: %d\n", nf)
@printf("π: null=%.4f  AAV=%.4f  CHARM=%.5f\n", π_null, π_aav, π_charm)
@printf("CHARM slab: contrast ~ N(%.3f, %.3f²), ec50 ~ N(%.2f, %.2f²)\n",
        μ_con, σ_con, μ_ec, σ_ec)
@printf("AAV slab: ec50_183 ~ N(%.2f, %.2f²)\n", μ_ea, σ_ea)
@printf("CHARM PIP > 0.5: %d\n", count(>(0.5), pips_charm))
@printf("CHARM PIP > 0.9: %d\n", count(>(0.9), pips_charm))
@printf("AAV PIP > 0.5: %d\n", count(>(0.5), pips_aav))
