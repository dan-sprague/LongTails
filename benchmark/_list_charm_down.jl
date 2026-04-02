include(joinpath(@__DIR__, "load_pmjtdj.jl"))
include(joinpath(@__DIR__, "charm_mixture.jl"))

using Printf

println("\nCHARM off-targets (PIP > 0.99, beta < 0, excluding PRNP):")
@printf("%-5s %-15s %8s %8s\n", "Rank", "Gene", "PIP", "beta")
println("-"^40)

order = sortperm(pip_charm, rev=true)
global rk = 0
for idx in order
    pip_charm[idx] < 0.99 && break
    beta_charm[idx] >= 0 && continue
    g = gene_names[fi[idx]]
    (g == "PRNP" || g == "") && continue
    global rk += 1
    @printf("%-5d %-15s %8.4f %8.3f\n", rk, g, pip_charm[idx], beta_charm[idx])
end
@printf("\nTotal: %d genes\n", rk)

# Save to file
open(joinpath(@__DIR__, "charm_offtargets_down_pip099.txt"), "w") do io
    @printf(io, "%-5s\t%-15s\t%8s\t%8s\n", "Rank", "Gene", "PIP", "beta")
    global rk2 = 0
    for idx in order
        pip_charm[idx] < 0.99 && break
        beta_charm[idx] >= 0 && continue
        g = gene_names[fi[idx]]
        (g == "PRNP" || g == "") && continue
        global rk2 += 1
        @printf(io, "%-5d\t%-15s\t%8.4f\t%8.3f\n", rk2, g, pip_charm[idx], beta_charm[idx])
    end
end
println("Saved: benchmark/charm_offtargets_down_pip099.txt")
