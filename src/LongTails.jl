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

# DESeq2 pipeline
include("size_factors.jl")
include("dispersion.jl")
include("glmgampoi.jl")   # fast Gamma-Poisson dispersion (fitType=:glmgampoi)

# Differential expression — formula interface + Wald/LRT on the NB-GLM
include("deg.jl")
include("apeglm.jl")   # apeGLM LFC shrinkage (used by deg(..., shrink=true))

# Constrained interaction model (CHARM reference-subtraction)
include("causal/interaction.jl")

# Public API — DESeq2
export estimate_size_factors, estimate_dispersions
export dispersion_mom, estimate_dispersions_gene
export fit_dispersion_trend, estimate_dispersions_map

# Public API — differential expression
export @deg, deg, DEGResult, vst, @vst

# Public API — constrained interaction model
export fit_interaction, InteractionResult

# Public API — L-BFGS
export LBFGSWorkspace, lbfgs!

# CHARM off-target detection
include("charm/types.jl")
include("charm/profiles.jl")
include("charm/sigmoid.jl")
include("charm/nmf.jl")
include("charm/io.jl")
include("charm/mixture.jl")

# Public API — CHARM
export CharmData, NMFResult, SigmoidFit, EMResult
export load_charm_data
export dose_level_means, ref_normalized_profile, fold_change_matrix
export fit_sigmoid, fit_charm_shape, sigmoid_at
export run_nmf, learn_tox_shapes
export em_mixture

end # module LongTails
