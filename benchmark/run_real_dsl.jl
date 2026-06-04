#!/usr/bin/env julia
using LongTails
using Printf

include(joinpath(@__DIR__, "load_pmjtdj.jl"))

function main()
    lut = load_lut()
    gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
    disp_map = load_dispersions()
    n_genes = length(gene_ids)

    use_nums = sort([n for (n,s) in lut if s.construct in ("PRNP173", "PRNP183")])
    K = build_count_matrix(use_nums, col_nums, count_cols, lines)
    constructs = [lut[n].construct for n in use_nums]
    mois = Float64[lut[n].moi for n in use_nums]

    baseMeans_approx = vec(sum(Float64.(K), dims=1)) ./ size(K, 1)
    disp = Float64[get(disp_map, gene_ids[j], 4.0/max(baseMeans_approx[j],1)+0.1) for j in 1:n_genes]
    println("Dispersions: $(sum(haskey(disp_map, g) for g in gene_ids))/$(n_genes) from DESeq2")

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
                           n_em=3, min_count=10.0)

    println(result)

    charm_pips = result.pips[:, 1]
    order = sortperm(charm_pips, rev=true)
    TPS = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

    println("\n" * "="^80)
    @printf("%-5s %-12s %10s %8s %4s\n", "Rank", "Gene", "CHARM PIP", "Art PIP", "TP")
    println("-"^50)
    for (rank, idx) in enumerate(order[1:min(30, length(charm_pips))])
        g = result.gene_names[idx]
        tp = g in TPS ? "***" : ""
        @printf("%-5d %-12s %10.4f %8.4f %4s\n",
                rank, g, charm_pips[idx], result.pips[idx, 2], tp)
    end

    println("\n" * "="^60)
    println("KNOWN TRUE POSITIVES")
    for gene in TPS
        idx = findfirst(==(gene), result.gene_names)
        if !isnothing(idx)
            rank = findfirst(==(idx), order)
            @printf("  %-10s CHARM=%.4f Art=%.4f Rank=%d/%d\n",
                    gene, charm_pips[idx], result.pips[idx, 2], rank, length(charm_pips))
        end
    end

    hc = result.hypers_charm; ha = result.hypers_artifact
    @printf("\nCHARM:    EC50≈%.0f Hill≈%.2f π=%.5f (%d PIP>0.5)\n",
            2^hc[1]-1, exp(hc[3]), result.pi_charm, count(>(0.5), charm_pips))
    @printf("Artifact: EC50≈%.0f Hill≈%.2f π=%.5f (%d PIP>0.5)\n",
            2^ha[1]-1, exp(ha[3]), result.pi_artifact, count(>(0.5), result.pips[:, 2]))
end

main()
