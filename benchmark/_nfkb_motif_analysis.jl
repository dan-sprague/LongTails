#!/usr/bin/env julia
# NF-kB motif analysis: detect GGGRNWYYCC in CHARM off-target promoters
# Correlate motif presence with emax and PIP from mixture model

using Printf, Statistics, CSV, DataFrames

include(joinpath(@__DIR__, "load_pmjtdj.jl"))
include(joinpath(@__DIR__, "charm_mixture.jl"))

# Load DESeq2-normalized counts for sigmoid fitting
nc_173 = Matrix(CSV.read(joinpath(@__DIR__, "export_nc_173.csv"), DataFrame)[:, 2:end])
nc_183 = Matrix(CSV.read(joinpath(@__DIR__, "export_nc_183.csv"), DataFrame)[:, 2:end])
moi_173 = Float64.(CSV.read(joinpath(@__DIR__, "export_meta_173.csv"), DataFrame).MOI)
moi_183 = Float64.(CSV.read(joinpath(@__DIR__, "export_meta_183.csv"), DataFrame).MOI)
gene_names_r = String.(CSV.read(joinpath(@__DIR__, "export_gene_meta.csv"), DataFrame).gene_name)

dose_groups_173 = [findall(moi_173 .== d) for d in unique_doses]
dose_groups_183 = [findall(moi_183 .== d) for d in unique_doses]
n_d = length(unique_doses)

# ══════════════════════════════════════════════════════════════════════════════
# Detect NF-kB motif in promoter sequences
# ══════════════════════════════════════════════════════════════════════════════

# NF-kB consensus: GGGRNWYYCC
# R=[AG], N=[ACGT], W=[AT], Y=[CT]
# Also check reverse complement: GGRRWNYCCC (approximation)

function has_nfkb_motif(seq::String)
    seq = uppercase(seq)
    # Forward: GGG[AG][ACGT][AT][CT][CT]CC
    fwd = r"GGG[AG][ACGT][AT][CT][CT]CC"
    # Reverse complement: GG[AG][AG][AT][ACGT][CT]CCC
    rev = r"GG[AG][AG][AT][ACGT][CT]CCC"
    return !isnothing(match(fwd, seq)) || !isnothing(match(rev, seq))
end

function count_nfkb_motifs(seq::String)
    seq = uppercase(seq)
    fwd = r"GGG[AG][ACGT][AT][CT][CT]CC"
    rev = r"GG[AG][AG][AT][ACGT][CT]CCC"
    n = 0
    for m in eachmatch(fwd, seq); n += 1; end
    for m in eachmatch(rev, seq); n += 1; end
    n
end

function load_fasta(path)
    seqs = Dict{String, String}()
    gene = ""
    for line in readlines(path)
        if startswith(line, ">")
            gene = line[2:end]
            seqs[gene] = ""
        else
            seqs[gene] *= strip(line)
        end
    end
    seqs
end

charm_seqs = load_fasta(joinpath(@__DIR__, "charm_promoters.fa"))
bg_seqs = load_fasta(joinpath(@__DIR__, "background_promoters.fa"))

# ══════════════════════════════════════════════════════════════════════════════
# Compute emax for each CHARM off-target (ref-normalized sigmoid fit)
# ══════════════════════════════════════════════════════════════════════════════

using Optim, ForwardDiff

gene_name_to_ridx = Dict(gene_names_r[i] => i for i in eachindex(gene_names_r))

function ref_norm_profile(gene_idx)
    frac = zeros(n_d)
    baseline_act = max(mean(nc_173[i, gene_idx] for i in dose_groups_173[1]), 1.0)
    baseline_ref = max(mean(nc_183[i, gene_idx] for i in dose_groups_183[1]), 0.5)
    ratio = baseline_act / baseline_ref
    for di in 1:n_d
        act = mean(nc_173[i, gene_idx] for i in dose_groups_173[di])
        ref = max(mean(nc_183[i, gene_idx] for i in dose_groups_183[di]), 0.5)
        frac[di] = (act / ref) / ratio
    end
    frac
end

function fit_sigmoid(logdoses_v, frac)
    n = length(logdoses_v)
    function sse(p)
        emax, logec50 = p
        s = 0.0
        for i in 1:n
            sig = 1.0 / (1.0 + exp(-(logdoses_v[i] - logec50)))
            s += (frac[i] - (1.0 + emax * sig))^2
        end
        s
    end
    g!(G, p) = copyto!(G, ForwardDiff.gradient(sse, p))
    h!(H, p) = copyto!(H, ForwardDiff.hessian(sse, p))

    start_e = minimum(frac) - 1.0
    mid_val = (1.0 + start_e / 2.0)
    mid_idx = argmin(abs.(frac .- mid_val))
    start_l = logdoses[mid_idx]

    td = TwiceDifferentiable(sse, g!, h!, [start_e, start_l])
    res = optimize(td, [start_e, start_l], Newton(),
                   Optim.Options(iterations=500, g_tol=1e-10))
    p = Optim.minimizer(res)
    return p[1], p[2]  # emax, logec50
end

# ══════════════════════════════════════════════════════════════════════════════
# Build results table
# ══════════════════════════════════════════════════════════════════════════════

# Get CHARM off-target genes (PIP > 0.99, beta < 0, not PRNP)
charm_genes = String[]
charm_pip = Float64[]
charm_beta = Float64[]

order = sortperm(pip_charm, rev=true)
for idx in order
    pip_charm[idx] < 0.99 && break
    beta_charm[idx] >= 0 && continue
    g = gene_names[fi[idx]]
    (g == "PRNP" || g == "") && continue
    push!(charm_genes, g)
    push!(charm_pip, pip_charm[idx])
    push!(charm_beta, beta_charm[idx])
end

# Build table
results = DataFrame(
    gene = String[],
    pip = Float64[],
    beta = Float64[],
    emax = Float64[],
    ec50_moi = Float64[],
    nfkb_motif = Bool[],
    nfkb_count = Int[],
)

for (i, gene) in enumerate(charm_genes)
    seq = get(charm_seqs, gene, "")
    ridx = get(gene_name_to_ridx, gene, nothing)

    motif = isempty(seq) ? false : has_nfkb_motif(seq)
    n_motif = isempty(seq) ? 0 : count_nfkb_motifs(seq)

    emax = NaN; ec50 = NaN
    if !isnothing(ridx)
        try
            frac = ref_norm_profile(ridx)
            emax, logec50 = fit_sigmoid(logdoses, frac)
            ec50 = 2^logec50 - 1
        catch
        end
    end

    push!(results, (gene=gene, pip=charm_pip[i], beta=charm_beta[i],
                    emax=emax, ec50_moi=ec50,
                    nfkb_motif=motif, nfkb_count=n_motif))
end

# ══════════════════════════════════════════════════════════════════════════════
# Print and save
# ══════════════════════════════════════════════════════════════════════════════

println("\n══ NF-kB Motif Analysis: CHARM Off-Targets (PIP > 0.99, beta < 0) ══")
println("Method: regex search for GGGRNWYYCC consensus (R=[AG], N=any, W=[AT], Y=[CT])")
println("Region: -2kb to +500bp from TSS (Ensembl GRCh38)")
println()

@printf("%-15s %8s %8s %8s %8s %6s %6s\n",
        "Gene", "PIP", "beta", "emax", "EC50", "NF-kB", "count")
println("-"^65)
for r in eachrow(results)
    @printf("%-15s %8.4f %8.3f %8.3f %8.0f %6s %6d\n",
            r.gene, r.pip, r.beta, r.emax, r.ec50_moi,
            r.nfkb_motif ? "YES" : "no", r.nfkb_count)
end

n_with = count(results.nfkb_motif)
n_without = nrow(results) - n_with
@printf("\nSummary: %d/%d (%.0f%%) have NF-kB motif\n", n_with, nrow(results), 100*n_with/nrow(results))

# Background rate
n_bg_with = count(has_nfkb_motif(s) for (_, s) in bg_seqs)
n_bg_total = length(bg_seqs)
@printf("Background: %d/%d (%.0f%%)\n", n_bg_with, n_bg_total, 100*n_bg_with/n_bg_total)
@printf("Enrichment: %.2fx\n", (n_with/nrow(results)) / (n_bg_with/n_bg_total))

# Fisher's exact test (manual 2x2)
a = n_with; b = nrow(results) - n_with
c = n_bg_with; d = n_bg_total - n_bg_with
@printf("Fisher's test: %d/%d vs %d/%d\n", a, a+b, c, c+d)

# Correlation with emax and pip
valid = .!isnan.(results.emax)
emax_v = results.emax[valid]
motif_v = Float64.(results.nfkb_motif[valid])

if sum(valid) > 5
    # Point-biserial correlation (motif vs emax)
    m1 = mean(emax_v[motif_v .== 1])
    m0 = mean(emax_v[motif_v .== 0])
    @printf("\nCorrelation with emax:\n")
    @printf("  Mean emax (with motif):    %.3f (n=%d)\n", m1, count(motif_v .== 1))
    @printf("  Mean emax (without motif): %.3f (n=%d)\n", m0, count(motif_v .== 0))
    @printf("  Difference: %.3f\n", m1 - m0)

    # Correlation with PIP
    pip_v = results.pip[valid]
    m1p = mean(pip_v[motif_v .== 1])
    m0p = mean(pip_v[motif_v .== 0])
    @printf("\nCorrelation with PIP:\n")
    @printf("  Mean PIP (with motif):    %.4f\n", m1p)
    @printf("  Mean PIP (without motif): %.4f\n", m0p)
end

# Save
CSV.write(joinpath(@__DIR__, "nfkb_motif_results.csv"), results)
println("\nSaved: benchmark/nfkb_motif_results.csv")
