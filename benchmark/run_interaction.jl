#!/usr/bin/env julia
# Run constrained interaction model on PMJTDJ data

using LongTails
using Printf

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

function main()
    lut = load_lut()
    gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
    disp_map = load_dispersions()
    n_genes = length(gene_ids)

    # Split by construct
    ref_nums = sort([n for (n,s) in lut if s.construct == "PRNP183"])
    act_nums = sort([n for (n,s) in lut if s.construct == "PRNP173"])

    K_ref = build_count_matrix(ref_nums, col_nums, count_cols, lines)
    K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)

    doses_ref = Float64[lut[n].moi for n in ref_nums]
    doses_act = Float64[lut[n].moi for n in act_nums]

    # Use DESeq2 dispersions where available
    ns_all = size(K_act, 1) + size(K_ref, 1)
    K_all = vcat(Float64.(K_act), Float64.(K_ref))
    sf_all = LongTails.estimate_size_factors(K_all)
    baseMeans = Float64[sum(K_all[i,j]/sf_all[i] for i in 1:ns_all)/ns_all for j in 1:n_genes]
    disp = Float64[get(disp_map, gene_ids[j], 4.0/max(baseMeans[j],1) + 0.1) for j in 1:n_genes]
    println("Dispersions: $(sum(haskey(disp_map, g) for g in gene_ids))/$(n_genes) from DESeq2")

    result = LongTails.fit_interaction(K_act, K_ref, doses_act, doses_ref;
                                        gene_names=gene_names,
                                        dispersions=disp,
                                        n_em=5, min_count=10.0,
                                        anchor_gene="PRNP")

    println(result)

    # Report
    TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]
    order = sortperm(result.pips, rev=true)

    println("\n" * "="^100)
    @printf("%-5s %-15s %8s %8s %10s %4s\n",
            "Rank", "Gene", "emax", "logEC50", "PIP", "TP")
    println("-"^100)
    for (rank, idx) in enumerate(order[1:min(50, length(order))])
        g = result.gene_names[idx]
        tp = g in TPS ? "***" : ""
        @printf("%-5d %-15s %8.3f %8.2f %10.4f %4s\n",
                rank, g, result.emaxs[idx], result.logec50s[idx],
                result.pips[idx], tp)
        result.pips[idx] < 0.01 && rank > 30 && break
    end

    println("\n" * "="^60)
    println("KNOWN TRUE POSITIVES")
    for gene in TPS
        idx = findfirst(==(gene), result.gene_names)
        isnothing(idx) && (println("  $gene: not found"); continue)
        rank = findfirst(==(idx), order)
        @printf("  %-10s emax=%.3f EC50≈%.0f PIP=%.4f rank=%d/%d\n",
                gene, result.emaxs[idx], 2^result.logec50s[idx]-1,
                result.pips[idx], rank, length(result.pips))
    end
end

main()
