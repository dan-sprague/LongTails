module LongTails

using LinearAlgebra: qr, Diagonal, cholesky, diag, dot, I
using Random: AbstractRNG, randn, rand, MersenneTwister
using Printf: @printf, @sprintf
using Base.Threads: @threads, nthreads, threadid

# Core math (no external deps)
include("specfun.jl")
include("math.jl")
include("negbin.jl")
include("lbfgs.jl")
include("validation.jl")

# DESeq2 dispersion pipeline
include("size_factors.jl")
include("dispersion.jl")
include("glmgampoi.jl")   # fast Gamma-Poisson dispersion (fitType=:glmgampoi)

# Differential expression — formula interface + Wald/LRT on the NB-GLM
include("deg.jl")
include("apeglm.jl")      # apeGLM LFC shrinkage (used by deg(..., shrink=true))

# Public API — dispersion
export estimate_size_factors, estimate_dispersions
export dispersion_mom, estimate_dispersions_gene
export fit_dispersion_trend, estimate_dispersions_map

# Public API — differential expression
export @deg, deg, DEGResult, vst, @vst

# Public API — L-BFGS
export LBFGSWorkspace, lbfgs!

end # module LongTails
