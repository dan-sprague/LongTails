#!/usr/bin/env julia
# Fit a sigmoid to every gene via MCLMC, then rank by similarity to PRNP.
using LongTails
using Printf
using Random
using LinearAlgebra: dot

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

function sigmoid_neglogpost(params, counts, log_ref, log_doses, sf, phi)
    offset, emax, logec50, loghill = params
    hill = exp(loghill)
    ll = zero(offset)
    for i in eachindex(counts)
        frac = one(offset) / (one(offset) + exp(-hill * (log_doses[i] - logec50)))
        log_mu = log_ref[i] + offset + emax * frac
        mu = max(exp(log_mu) * sf[i], 1e-10)
        r = phi
        p = r / (r + mu)
        ll += LongTails._loggamma(counts[i] + r) -
              LongTails._loggamma(counts[i] + one(counts[i])) -
              LongTails._loggamma(r) + r * log(p) + counts[i] * log1p(-p)
    end
    # Weak priors — let the data speak
    lp = -0.5 * offset^2 -
         0.5 * (emax / 3.0)^2 -
         0.5 * ((logec50 - 12.0) / 5.0)^2 -
         0.5 * (loghill / 2.0)^2
    return -(ll + lp)
end

function main()
    lut = load_lut()
    gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
    disp_map = load_dispersions()
    n_genes = length(gene_ids)

    # Build count matrix: PRNP173 vs PRNP183
    use_173 = sort([n for (n,s) in lut if s.construct == "PRNP173"])
    use_183 = sort([n for (n,s) in lut if s.construct == "PRNP183"])

    K_173 = build_count_matrix(use_173, col_nums, count_cols, lines)
    K_183 = build_count_matrix(use_183, col_nums, count_cols, lines)

    doses_173 = Float64[lut[n].moi for n in use_173]
    doses_183 = Float64[lut[n].moi for n in use_183]
    ld_173 = log2.(doses_173 .+ 1.0)

    ns_173 = length(use_173)
    ns_183 = length(use_183)

    # Size factors
    sf_173 = LongTails._compute_sf(K_173)
    sf_183 = LongTails._compute_sf(K_183)

    # Dose-matched reference means from PRNP183
    unique_mois = sort(unique(doses_183))
    log_ref_means = zeros(n_genes, ns_173)
    for j in 1:n_genes
        dose_means = Dict{Float64, Float64}()
        for moi in unique_mois
            mk = doses_183 .== moi
            vals = K_183[mk, j]
            sf_mk = sf_183[mk]
            dose_means[moi] = max(sum(vals ./ sf_mk) / sum(mk), 0.1)
        end
        for i in 1:ns_173
            log_ref_means[j, i] = log(dose_means[doses_173[i]])
        end
    end

    # Filter: control mean ≥ 10
    ctrl = doses_173 .== 0.0
    ctrl_idx = findall(ctrl)
    ctrl_mean = Float64[sum(K_173[i, j] for i in ctrl_idx) / length(ctrl_idx) for j in 1:n_genes]
    baseMeans = vec(sum(Float64.(K_173), dims=1)) ./ ns_173
    gene_mask = ctrl_mean .>= 10.0
    fi = findall(gene_mask)
    nf = length(fi)
    println("Filtered: $nf / $n_genes genes")

    # Dispersions
    α = Float64[get(disp_map, gene_ids[j], 4.0/max(baseMeans[j],1)+0.1) for j in 1:n_genes]
    phis = clamp.(1.0 ./ α[fi], 0.01, 1000.0)

    # ── Fit every gene ──
    println("Fitting $nf genes with MCLMC (4-param sigmoid)...")
    post_means = zeros(nf, 4)   # [offset, emax, logec50, loghill]
    post_stds  = zeros(nf, 4)

    t0 = time()
    Threads.@threads for idx in 1:nf
        j = fi[idx]
        counts_j = collect(Float64, K_173[:, j])
        log_ref_j = collect(Float64, log_ref_means[j, :])

        f = p -> sigmoid_neglogpost(p, counts_j, log_ref_j, ld_173, sf_173, phis[idx])
        inv_mass = Float64[1.0, 3.0^2, 5.0^2, 2.0^2]
        x0 = Float64[0.0, 0.0, 12.0, 0.0]

        samples, _, _, _ = LongTails.mclmc_sample(f, x0;
            n_warmup=300, n_samples=500, inv_mass_diag=inv_mass)

        for k in 1:4
            col = @view samples[:, k]
            m = sum(col) / length(col)
            post_means[idx, k] = m
            post_stds[idx, k] = sqrt(sum((x - m)^2 for x in col) / (length(col) - 1))
        end
    end
    elapsed = time() - t0
    @printf("Done in %.1f seconds (%.0f genes/sec)\n", elapsed, nf / elapsed)

    # ── Find PRNP and rank by similarity ──
    gnf = gene_names[fi]
    prnp_idx = findfirst(==("PRNP"), gnf)
    if isnothing(prnp_idx)
        println("PRNP not found in filtered genes!")
        return
    end

    prnp_params = post_means[prnp_idx, :]
    @printf("\nPRNP posterior mean: offset=%.3f emax=%.3f EC50≈%.0f (log2=%.2f) Hill≈%.2f (loghill=%.3f)\n",
            prnp_params[1], prnp_params[2], 2^prnp_params[3]-1, prnp_params[3],
            exp(prnp_params[4]), prnp_params[4])
    @printf("PRNP posterior std:  offset=%.3f emax=%.3f logec50=%.3f loghill=%.3f\n",
            post_stds[prnp_idx, 1], post_stds[prnp_idx, 2],
            post_stds[prnp_idx, 3], post_stds[prnp_idx, 4])

    # Distance: Mahalanobis-like using PRNP posterior std as scale
    # Compare [emax, logec50, loghill] (skip offset — it's gene-specific baseline)
    prnp_emax = prnp_params[2]
    prnp_ec50 = prnp_params[3]
    prnp_hill = prnp_params[4]
    σ_emax = max(post_stds[prnp_idx, 2], 0.1)
    σ_ec50 = max(post_stds[prnp_idx, 3], 0.1)
    σ_hill = max(post_stds[prnp_idx, 4], 0.1)

    distances = Float64[]
    for idx in 1:nf
        de = (post_means[idx, 2] - prnp_emax) / σ_emax
        dc = (post_means[idx, 3] - prnp_ec50) / σ_ec50
        dh = (post_means[idx, 4] - prnp_hill) / σ_hill
        push!(distances, sqrt(de^2 + dc^2 + dh^2))
    end

    order = sortperm(distances)
    TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

    println("\n" * "="^100)
    @printf("%-5s %-14s %8s %8s %10s %8s %8s %4s\n",
            "Rank", "Gene", "emax", "EC50", "logec50", "Hill", "Dist", "TP")
    println("-"^100)
    for (rank, idx) in enumerate(order[1:min(50, nf)])
        g = gnf[idx]
        tp = g in TPS ? "***" : ""
        ec50_moi = 2^post_means[idx, 3] - 1
        hill = exp(post_means[idx, 4])
        @printf("%-5d %-14s %8.3f %8.0f %10.2f %8.2f %8.2f %4s\n",
                rank, g, post_means[idx, 2], ec50_moi, post_means[idx, 3],
                hill, distances[idx], tp)
    end

    println("\n" * "="^60)
    println("KNOWN TRUE POSITIVES")
    for gene in TPS
        idx = findfirst(==(gene), gnf)
        if !isnothing(idx)
            rank = findfirst(==(idx), order)
            @printf("  %-10s emax=%.3f EC50≈%.0f Hill=%.2f dist=%.2f rank=%d/%d\n",
                    gene, post_means[idx, 2], 2^post_means[idx, 3]-1,
                    exp(post_means[idx, 4]), distances[idx], rank, nf)
        end
    end
end

main()
