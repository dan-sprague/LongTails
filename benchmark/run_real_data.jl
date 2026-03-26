#!/usr/bin/env julia
#
# Run LongTails on real SVGp12 PMJTDJ data: PRNP173 vs PRNP183.
# Known true positives: PRNP, CXCL1, CXCL6, TFPI2, IL1B
#
# Usage: julia --project=. benchmark/run_real_data.jl
#

using LongTails
using Printf
using DelimitedFiles

const DATA_DIR = joinpath(dirname(@__DIR__), "..", "u19_rnaseq", "data")
const ANALYSIS_DIR = joinpath(dirname(@__DIR__), "..", "u19_rnaseq", "analysis", "dose_response")
const TRUE_POSITIVES = ["PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B"]

# =============================================================================
# Load LUT
# =============================================================================

function load_lut()
    lut_path = joinpath(DATA_DIR, "20260307_LUTDan_SVG_PMJTDJ (1).csv")
    samples = Dict{Int, NamedTuple{(:name, :construct, :moi, :batch), Tuple{String, String, Int, String}}}()

    for line in readlines(lut_path)[2:end]
        parts = split(line, ',')
        num = parse(Int, replace(parts[1], "#" => ""))
        num > 108 && continue  # skip anchors

        name = parts[2]
        m = match(r"^([^_]+)_(PRNP\d+)_([^_]+)_(B\d+)_(R\d+)$", name)
        isnothing(m) && continue

        moi_str = m.captures[3]
        moi = if moi_str == "0k"
            0
        elseif moi_str == "0.5k"
            500
        else
            parse(Int, replace(moi_str, "k" => "")) * 1000
        end

        samples[num] = (name=name, construct=String(m.captures[2]),
                        moi=moi, batch=String(m.captures[4]))
    end
    return samples
end

# =============================================================================
# Load expression matrix
# =============================================================================

function load_expression()
    expr_path = joinpath(DATA_DIR, "PMJTDJ_results", "PMJTDJ-expression-matrix.tsv")
    println("Loading $expr_path...")

    lines = readlines(expr_path)
    header = split(lines[1], '\t')

    # Find count columns
    count_cols = Int[]
    col_nums = Int[]
    for (i, h) in enumerate(header)
        m = match(r"PMJTDJ_(\d+)_count", h)
        if !isnothing(m)
            push!(count_cols, i)
            push!(col_nums, parse(Int, m.captures[1]))
        end
    end

    gene_ids = String[]
    gene_names = String[]
    n_genes = length(lines) - 1

    # Pre-scan for gene info
    for line in lines[2:end]
        parts = split(line, '\t')
        push!(gene_ids, parts[1])
        push!(gene_names, parts[2])
    end

    # Build count matrix (samples × genes after filtering to 173/183)
    return gene_ids, gene_names, count_cols, col_nums, lines
end

# =============================================================================
# Load DESeq2 dispersions
# =============================================================================

function load_dispersions()
    path = joinpath(ANALYSIS_DIR, "pmjtdj_dispersions.csv")
    disp = Dict{String, Float64}()
    for line in readlines(path)[2:end]
        parts = split(replace(line, "\"" => ""), ',')
        disp[parts[1]] = parse(Float64, parts[3])
    end
    return disp
end

# =============================================================================
# Main
# =============================================================================

function main()
    lut = load_lut()
    gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
    disp_map = load_dispersions()
    n_genes = length(gene_ids)

    # Filter to PRNP173 and PRNP183 samples
    active_nums = sort([n for (n, s) in lut if s.construct == "PRNP173"])
    control_nums = sort([n for (n, s) in lut if s.construct == "PRNP183"])
    all_nums = vcat(active_nums, control_nums)
    n_samples = length(all_nums)

    println("PRNP173: $(length(active_nums)) samples")
    println("PRNP183: $(length(control_nums)) samples")

    # Build count matrix (n_samples × n_genes)
    # Map col_nums to indices in count_cols
    num_to_colidx = Dict(col_nums[i] => count_cols[i] for i in 1:length(col_nums))

    K = zeros(Float64, n_samples, n_genes)
    for (si, num) in enumerate(all_nums)
        colidx = num_to_colidx[num]
        for (gi, line) in enumerate(lines[2:end])
            parts = split(line, '\t')
            K[si, gi] = round(parse(Float64, parts[colidx]))  # round fractional counts
        end
    end

    # Build design vectors
    construct_vec = [lut[n].construct for n in all_nums]
    moi_vec = Float64[lut[n].moi for n in all_nums]

    println("Count matrix: $(size(K, 1)) samples × $(size(K, 2)) genes")
    println("MOIs: $(sort(unique(Int.(moi_vec))))")

    # DESeq2 dispersions
    deseq_disp = Float64[get(disp_map, gene_ids[j], NaN) for j in 1:n_genes]
    has_disp = .!isnan.(deseq_disp)
    println("Genes with DESeq2 dispersions: $(sum(has_disp)) / $n_genes")

    # Replace missing with trend estimate
    valid_bm = Float64[]
    valid_disp = Float64[]
    for j in 1:n_genes
        if has_disp[j]
            bm = sum(K[:, j]) / n_samples
            if bm > 1
                push!(valid_bm, bm)
                push!(valid_disp, deseq_disp[j])
            end
        end
    end
    # Simple trend: median dispersion for missing
    med_disp = sort(valid_disp)[length(valid_disp) ÷ 2]
    for j in 1:n_genes
        if isnan(deseq_disp[j])
            deseq_disp[j] = med_disp
        end
    end

    # --- Define model ---
    model = @doseresponse begin
        @dag begin
            Dose → CHARM → Genes
            Dose → Toxicity → Genes
        end

        @conditions begin
            Sparse(:CHARM, :construct, [:PRNP173])
            Dense(:Toxicity, :construct, [:PRNP173, :PRNP183])
        end

        dose = :MOI
        dose_transform = x -> log2(x + 1)
    end

    design = (MOI = moi_vec, construct = construct_vec)

    # --- Fit ---
    result = LongTails.fit(model, K, design;
                           gene_names=gene_names,
                           dispersions=deseq_disp,
                           n_em=5, n_lbfgs=50, min_count=10.0,
                           max_components=2)

    # --- Results ---
    total_pip = vec(sum(result.pips, dims=2))
    order = sortperm(total_pip, rev=true)

    println("\n" * "="^80)
    println("TOP 30 GENES BY PIP")
    println("="^80)
    @printf("%-6s %-18s %-15s %8s", "Rank", "Gene", "ID", "PIP")
    for k in 1:result.n_components
        @printf(" %8s", "Comp$k")
    end
    println("   TP")
    println("-"^80)

    for (rank, idx) in enumerate(order[1:min(30, n_genes)])
        gene = gene_names[idx]
        is_tp = gene in TRUE_POSITIVES ? "***" : ""
        @printf("%-6d %-18s %-15s %8.4f", rank, gene, gene_ids[idx], total_pip[idx])
        for k in 1:result.n_components
            @printf(" %8.4f", result.pips[idx, k])
        end
        println("   $is_tp")
    end

    # --- Known true positives ---
    println("\n" * "="^80)
    println("KNOWN TRUE POSITIVES")
    println("="^80)
    for gene in TRUE_POSITIVES
        idx = findfirst(==(gene), gene_names)
        if !isnothing(idx)
            rank = findfirst(==(idx), order)
            pip = total_pip[idx]
            @printf("  %-10s PIP=%.4f  Rank=%d/%d\n", gene, pip, rank, sum(result.gene_mask))
        else
            println("  $gene: NOT FOUND")
        end
    end

    println("\nModel: $(result.n_components) components")
    for k in 1:result.n_components
        h = result.hypers[k]
        @printf("  Component %d: EC50≈%.0f, Hill≈%.2f, π=%.5f\n",
                k, 2^h[1]-1, exp(h[3]), result.pi_estimates[k])
    end
end

main()
