#!/usr/bin/env julia
#
# Gibbs sampler on real SVGp12 PMJTDJ: PRNP173 vs PRNP183.
# Usage: julia --project=. benchmark/run_real_gibbs.jl
#

using LongTails
using Printf

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

const TRUE_POSITIVES = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

function main()
    lut = load_lut()
    gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
    disp_map = load_dispersions()
    n_genes = length(gene_ids)

    active_nums = sort([n for (n, s) in lut if s.construct == "PRNP173"])
    control_nums = sort([n for (n, s) in lut if s.construct == "PRNP183"])
    println("PRNP173: $(length(active_nums)),  PRNP183: $(length(control_nums))")

    K_173 = build_count_matrix(active_nums, col_nums, count_cols, lines)
    K_183 = build_count_matrix(control_nums, col_nums, count_cols, lines)
    mois_173 = Float64[lut[n].moi for n in active_nums]
    mois_183 = Float64[lut[n].moi for n in control_nums]

    n_173 = length(active_nums)
    log_doses = log2.(mois_173 .+ 1.0)

    # Size factors
    sf_173 = LongTails.estimate_size_factors(round.(Int, K_173))
    sf_183 = LongTails.estimate_size_factors(round.(Int, K_183))

    # Reference means from 183
    unique_mois = sort(unique(mois_183))
    log_ref = zeros(n_genes, n_173)
    for j in 1:n_genes
        gene_183 = K_183[:, j] ./ sf_183
        for moi in unique_mois
            mask = mois_183 .== moi
            dm = max(sum(gene_183[mask]) / sum(mask), 0.1)
            for i in 1:n_173
                if mois_173[i] == moi
                    log_ref[j, i] = log(dm)
                end
            end
        end
    end

    # Dispersions
    baseMeans = Float64[sum(K_173[i, j] / sf_173[i] for i in 1:n_173) / n_173 for j in 1:n_genes]
    α = Float64[get(disp_map, gene_ids[j], 4.0 / max(baseMeans[j], 1) + 0.1) for j in 1:n_genes]

    # Filter
    ctrl_mask = mois_173 .== 0
    ctrl_mean = Float64[sum(K_173[i, j] for i in findall(ctrl_mask)) / sum(ctrl_mask) for j in 1:n_genes]
    deseq_mask = [haskey(disp_map, gid) for gid in gene_ids]
    gene_mask = BitVector((ctrl_mean .>= 10) .& deseq_mask)
    println("Filtered: $(sum(gene_mask)) / $n_genes")

    # Null LLs
    null_lls = fill(-Inf, n_genes)
    for j in 1:n_genes
        gene_mask[j] || continue
        ref_j = log_ref[j, :]
        total_k = sum(K_173[i, j] / sf_173[i] for i in 1:n_173)
        total_ref = sum(exp(ref_j[i]) for i in 1:n_173)
        offset = log(max(total_k / max(total_ref, 1e-10), 0.01))
        ll = 0.0
        for i in 1:n_173
            μ = max(exp(ref_j[i] + offset) * sf_173[i], 1e-10)
            ll += LongTails.nb_logpmf(K_173[i, j], μ, α[j])
        end
        null_lls[j] = ll
    end

    # Gibbs
    println("\n--- Gibbs sampler (200 warmup + 500 samples) ---")
    result = LongTails.gibbs(K_173, log_doses, sf_173, α, gene_mask, null_lls,
                              log_ref, 1:n_173;
                              n_warmup=200, n_samples=500, n_lbfgs=30)

    # Results
    order = sortperm(result.pip, rev=true)
    println("\n" * "="^70)
    @printf("%-5s %-15s %8s %10s %8s %4s\n", "Rank", "Gene", "PIP", "EC50", "Hill", "TP")
    println("-"^55)
    for (rank, idx) in enumerate(order[1:min(30, n_genes)])
        g = gene_names[idx]
        tp = g in TRUE_POSITIVES ? "***" : ""
        ec = result.ec50_posterior[idx] != 0 ? @sprintf("%.0f", 2^result.ec50_posterior[idx]-1) : "-"
        hi = result.hill_posterior[idx] != 0 ? @sprintf("%.2f", exp(result.hill_posterior[idx])) : "-"
        @printf("%-5d %-15s %8.4f %10s %8s %4s\n", rank, g, result.pip[idx], ec, hi, tp)
    end

    println("\n" * "="^70)
    println("KNOWN TRUE POSITIVES")
    for gene in TRUE_POSITIVES
        idx = findfirst(==(gene), gene_names)
        if !isnothing(idx)
            rank = findfirst(==(idx), order)
            @printf("  %-10s PIP=%.4f  Rank=%d/%d\n", gene, result.pip[idx], rank, sum(gene_mask))
        end
    end

    # Trace
    n_sw = size(result.hyper_traces, 1)
    println("\nFinal hyperparameters:")
    h = result.hyper_traces[end, :]
    @printf("  EC50≈%.0f  Hill≈%.2f  π=%.5f  active=%d\n",
            2^h[1]-1, exp(h[3]), h[5], result.n_active_trace[end])

    n_pip05 = count(>(0.5), result.pip)
    n_pip01 = count(>(0.1), result.pip)
    println("\nPIP>0.5: $n_pip05  PIP>0.1: $n_pip01")
end

main()
