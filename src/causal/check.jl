# =============================================================================
# Identifiability analysis
# =============================================================================

"""
    check(model::DoseResponseModel)
    check(model::DoseResponseModel, coldata::DataFrame)

Analyze the causal structure for identifiability. Reports which components
are estimable, auto-detects reference constructs, and warns about
confounded paths.

If `coldata` is provided, also validates that required columns exist and
levels match.
"""
struct IdentifiabilityReport
    identifiable::Dict{Symbol, Bool}
    references::Dict{Symbol, Symbol}  # sparse mechanism => reference construct
    warnings::Vector{String}
    info::Vector{String}
end

function Base.show(io::IO, r::IdentifiabilityReport)
    println(io, "Identifiability Report")
    println(io, "=" ^ 50)

    for msg in r.info
        println(io, "  ✓ ", msg)
    end

    if !isempty(r.warnings)
        println(io)
        for msg in r.warnings
            println(io, "  ⚠ ", msg)
        end
    end

    println(io)
    println(io, "Components:")
    for (name, ok) in r.identifiable
        status = ok ? "identifiable" : "NOT identifiable"
        ref = get(r.references, name, nothing)
        ref_str = isnothing(ref) ? "" : " (reference: $ref)"
        println(io, "  $name: $status$ref_str")
    end
end

function check(model::DoseResponseModel)
    identifiable = Dict{Symbol, Bool}()
    references = Dict{Symbol, Symbol}()
    warnings = String[]
    info = String[]

    mechs = model.mechanisms
    sparse_mechs = [m for m in mechs if m.sparsity isa Sparse]
    dense_mechs = [m for m in mechs if m.sparsity isa Dense]

    # Collect active_in sets per mechanism, per covariate
    active_sets = Dict{Symbol, Dict{Symbol, Set{Symbol}}}()
    for m in mechs
        active_sets[m.name] = Dict(k => Set(v) for (k, v) in m.active_in)
    end

    # For each covariate, check separation
    all_covars = Set{Symbol}()
    for m in mechs
        union!(all_covars, keys(m.active_in))
    end

    for covar in all_covars
        # Gather active sets under this covariate
        mech_sets = Dict{Symbol, Set{Symbol}}()
        for m in mechs
            if haskey(active_sets[m.name], covar)
                mech_sets[m.name] = active_sets[m.name][covar]
            end
        end

        all_levels = union(values(mech_sets)...)

        for m in sparse_mechs
            haskey(mech_sets, m.name) || continue
            my_set = mech_sets[m.name]

            # Find levels where this sparse mechanism is NOT active
            not_me = setdiff(all_levels, my_set)

            if !isempty(not_me)
                identifiable[m.name] = true

                # The reference is a level where dense mechanisms are active
                # but this sparse one isn't
                for level in not_me
                    # Prefer levels that belong to a dense component
                    for dm in dense_mechs
                        if haskey(mech_sets, dm.name) && level ∈ mech_sets[dm.name]
                            references[m.name] = level
                            push!(info,
                                "$(m.name): identifiable — $(covar)=$(level) " *
                                "has $(dm.name) only, serves as reference")
                            @goto found_ref
                        end
                    end
                end
                # No dense component at that level, but still identifiable by absence
                ref = first(not_me)
                references[m.name] = ref
                push!(info, "$(m.name): identifiable — absent from $(covar)=$(ref)")
                @label found_ref
            else
                # Sparse mechanism active everywhere — check if distinguishable
                # by parameter constraints or different kinetics
                identifiable[m.name] = false
                others = [n for (n, _) in mech_sets if n != m.name]
                push!(warnings,
                    "$(m.name): NOT identifiable — active in same $(covar) " *
                    "levels as $(join(others, ", ")). " *
                    "Add a control construct or parameter constraints.")
            end
        end

        # Dense mechanisms are always estimable if they have a unique level
        for m in dense_mechs
            haskey(mech_sets, m.name) || continue
            identifiable[m.name] = true
            push!(info, "$(m.name): Dense — estimated from reference construct")
        end
    end

    # Handle mechanisms with no active_in
    for m in mechs
        haskey(identifiable, m.name) && continue
        if isempty(m.active_in)
            if length(mechs) == 1
                identifiable[m.name] = true
                push!(info, "$(m.name): only mechanism, always active")
            else
                identifiable[m.name] = false
                push!(warnings, "$(m.name): no active_in and multiple mechanisms — not identifiable")
            end
        end
    end

    # Report parameter structure
    for m in mechs
        for (pname, pspec) in m.params
            if pspec isa Hierarchical && !isempty(pspec.varies_by)
                push!(info, "$(m.name).$pname varies by $(pspec.varies_by)")
            end
        end
    end

    # Mixture summary
    n_sparse = length(sparse_mechs)
    n_dense = length(dense_mechs)
    sparsity_strs = String[]
    for m in sparse_mechs
        π_str = isnothing(m.sparsity.expected) ? "π estimated" : "π=$(m.sparsity.expected)"
        push!(sparsity_strs, "$(m.name) ($π_str)")
    end
    push!(info, "Mixture: Null + $(join(sparsity_strs, " + "))")
    if n_dense > 0
        push!(info, "Reference-subtracted: $(join([m.name for m in dense_mechs], ", "))")
    end

    IdentifiabilityReport(identifiable, references, warnings, info)
end
