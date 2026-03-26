# =============================================================================
# Core types for TxCDR causal dose-response models
# =============================================================================

# --- Sparsity strategies ---

"""
    Sparse(; expected=nothing)

Spike-and-slab component: genes are discovered via mixture model.
`expected` is the prior proportion of genes (nothing = estimate via empirical Bayes).
"""
struct Sparse
    expected::Union{Float64, Nothing}
    function Sparse(; expected::Union{Float64, Nothing}=nothing)
        if expected !== nothing
            0 < expected < 1 || throw(ArgumentError("expected must be in (0, 1), got $expected"))
        end
        new(expected)
    end
end

"""
    Dense()

Dense component: estimated directly from a reference construct.
The reference is auto-detected from the condition sets.
"""
struct Dense end

const SparsityType = Union{Sparse, Dense}

# --- Parameter specifications ---

"""How a sigmoid parameter is modeled across genes within a component."""
abstract type ParameterSpec end

"""
    Hierarchical(; varies_by=Symbol[])

Parameter is partially pooled across genes within the component.
Population mean and variance are estimated via EM.
Optionally varies by covariates (e.g., `varies_by = :cell_line`).
"""
struct Hierarchical <: ParameterSpec
    varies_by::Vector{Symbol}
end
function Hierarchical(; varies_by=Symbol[])
    v = varies_by isa Symbol ? [varies_by] : collect(Symbol, varies_by)
    Hierarchical(v)
end

"""
    PerGene()

Parameter is estimated independently per gene with a weak prior.
"""
struct PerGene <: ParameterSpec end

# --- Mechanism ---

"""
A causal mechanism linking dose to gene expression changes.

- `name`: identifier (e.g., :CHARM, :Toxicity)
- `sparsity`: Sparse (spike-and-slab) or Dense (reference subtraction)
- `active_in`: Dict mapping covariate => levels where this mechanism is active
- `params`: parameter specifications (defaults: ec50/hill Hierarchical, emax PerGene)
- `reference`: auto-detected reference construct (populated by check())
"""
struct Mechanism
    name::Symbol
    sparsity::SparsityType
    active_in::Dict{Symbol, Vector{Symbol}}
    params::Dict{Symbol, ParameterSpec}
end

function Mechanism(name::Symbol, sparsity::SparsityType;
                   active_in=Dict{Symbol, Vector{Symbol}}(),
                   params=Dict{Symbol, ParameterSpec}())
    # Defaults: ec50/hill hierarchical, emax per-gene
    full_params = Dict{Symbol, ParameterSpec}(
        :ec50 => Hierarchical(),
        :hill => Hierarchical(),
        :emax => PerGene(),
    )
    merge!(full_params, params)
    Mechanism(name, sparsity, active_in, full_params)
end

# --- Baseline specification ---

"""
Baseline expression model: log(mu) = X_baseline * β + sigmoid terms.
`terms` is a list of covariate names; intercept is always included.
"""
struct BaselineSpec
    terms::Vector{Symbol}
end
BaselineSpec() = BaselineSpec(Symbol[])

# --- Dose specification ---

"""Dose column and transform (e.g., log2(MOI + 1))."""
struct DoseSpec
    column::Symbol
    transform::Function
end
DoseSpec(col::Symbol) = DoseSpec(col, identity)

# --- Full model ---

"""
Complete causal dose-response model specification.
Produced by `@doseresponse`, consumed by `check()` and `fit()`.
"""
struct DoseResponseModel
    mechanisms::Vector{Mechanism}
    baseline::BaselineSpec
    dose::DoseSpec
    edges::Vector{Tuple{Symbol, Symbol, Symbol}}  # (from, mechanism, to)
    reference::Union{Symbol, Nothing}              # control construct name
    targets::Dict{Symbol, Symbol}                  # mechanism => target gene name
end

function Base.show(io::IO, m::DoseResponseModel)
    println(io, "DoseResponseModel")
    if !isnothing(m.reference)
        println(io, "  Reference: $(m.reference)")
    end
    println(io, "  Causal structure:")
    for (from, mech, to) in m.edges
        target_str = haskey(m.targets, mech) ? " (target: $(m.targets[mech]))" : ""
        println(io, "    $from → $mech → $to$target_str")
    end
    println(io, "  Mechanisms:")
    for mech in m.mechanisms
        sparsity_str = if mech.sparsity isa Sparse
            exp = mech.sparsity.expected
            isnothing(exp) ? "Sparse (π estimated)" : "Sparse (π=$exp)"
        else
            "Dense"
        end
        println(io, "    $(mech.name): $sparsity_str")
        for (covar, levels) in mech.active_in
            println(io, "      active_in $covar ∈ $levels")
        end
        for (p, spec) in mech.params
            if spec isa Hierarchical && !isempty(spec.varies_by)
                println(io, "      $p: Hierarchical (varies_by $(spec.varies_by))")
            elseif spec isa Hierarchical
                println(io, "      $p: Hierarchical")
            else
                println(io, "      $p: PerGene")
            end
        end
    end
    if !isempty(m.baseline.terms)
        println(io, "  Baseline: ~ 1 + $(join(m.baseline.terms, " + "))")
    else
        println(io, "  Baseline: ~ 1")
    end
    print(io, "  Dose: $(m.dose.column)")
end
