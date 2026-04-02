include(joinpath(@__DIR__, "load_pmjtdj.jl"))
include(joinpath(@__DIR__, "charm_mixture.jl"))

using Printf

# Background set: null genes (PIP_null > 0.99) + tox genes (PIP_tox > 0.5)
# Want ~200 genes for a well-powered background

bg_genes = String[]

# Tox genes first
order_tox = sortperm(pip_tox, rev=true)
for idx in order_tox
    pip_tox[idx] < 0.5 && break
    g = gene_names[fi[idx]]
    (g == "" || g == "PRNP") && continue
    g in bg_genes && continue
    push!(bg_genes, g)
end
n_tox = length(bg_genes)

# Then null genes
order_null = sortperm(pip_null, rev=true)
for idx in order_null
    length(bg_genes) >= 500 && break
    pip_null[idx] < 0.99 && break
    g = gene_names[fi[idx]]
    (g == "" || g == "PRNP") && continue
    g in bg_genes && continue
    push!(bg_genes, g)
end

@printf("Background: %d tox + %d null = %d total\n", n_tox, length(bg_genes) - n_tox, length(bg_genes))

open(joinpath(@__DIR__, "background_genes.txt"), "w") do io
    for g in bg_genes
        println(io, g)
    end
end
println("Saved: benchmark/background_genes.txt")
