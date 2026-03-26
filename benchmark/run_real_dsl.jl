#!/usr/bin/env julia
# Test the full DSL → fit pipeline on real PMJTDJ data
using LongTails
using Printf

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

function main()
    lut = load_lut()
    gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
    disp_map = load_dispersions()
    n_genes = length(gene_ids)

    # Only PRNP173 + PRNP183 samples
    use_nums = sort([n for (n,s) in lut if s.construct in ("PRNP173", "PRNP183")])
    K = build_count_matrix(use_nums, col_nums, count_cols, lines)
    constructs = [lut[n].construct for n in use_nums]
    mois = Float64[lut[n].moi for n in use_nums]

    # Dispersions — use DESeq2 values, fallback trend for missing
    baseMeans_approx = vec(sum(Float64.(K), dims=1)) ./ size(K, 1)
    disp = Float64[get(disp_map, gene_ids[j], 4.0/max(baseMeans_approx[j],1)+0.1) for j in 1:n_genes]

    # Model
    model = @doseresponse begin
        @dag begin
            Dose → CHARM  → target(PRNP) && Genes
            Dose → Capsid → Genes
        end
        reference = :PRNP183
        dose = :MOI
        dose_transform = x -> log2(x + 1)
    end

    println(model)

    design = (MOI = mois, construct = constructs)

    result = LongTails.fit(model, K, design;
                           gene_names=gene_names,
                           dispersions=disp,
                           n_em=3, min_count=10.0,
                           σ_anchor=1.0, pi_prior=15.0)

    println(result)

    # Top genes
    order = sortperm(result.pips, rev=true)
    TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

    println("\n" * "="^60)
    @printf("%-5s %-12s %8s %4s\n", "Rank", "Gene", "PIP", "TP")
    println("-"^35)
    for (rank, idx) in enumerate(order[1:min(20, length(result.pips))])
        g = result.gene_names[idx]
        tp = g in TPS ? "***" : ""
        @printf("%-5d %-12s %8.4f %4s\n", rank, g, result.pips[idx], tp)
    end

    println("\n" * "="^60)
    println("KNOWN TRUE POSITIVES")
    for gene in TPS
        idx = findfirst(==(gene), result.gene_names)
        if !isnothing(idx)
            rank = findfirst(==(idx), order)
            @printf("  %-10s PIP=%.4f Rank=%d/%d\n", gene, result.pips[idx], rank, sum(result.gene_mask))
        end
    end
end

main()
