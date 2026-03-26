# =============================================================================
# @doseresponse DSL macro
#
# Syntax:
#   model = @doseresponse begin
#       @dag begin
#           Dose → CHARM  → target(PRNP) && Genes
#           Dose → Capsid → Genes
#       end
#       reference = :PRNP183
#       dose = :MOI
#       dose_transform = x -> log2(x + 1)
#   end
# =============================================================================

macro doseresponse(block)
    return esc(_parse_doseresponse(block))
end

function _parse_doseresponse(block::Expr)
    block.head == :block || error("@doseresponse requires a begin...end block")

    edges = nothing
    targets = nothing
    baseline_expr = nothing
    dose_expr = nothing
    dose_transform_expr = nothing
    reference_expr = nothing

    for stmt in block.args
        stmt isa LineNumberNode && continue
        if _is_macro_call(stmt, :dag)
            edges, targets = _parse_dag(stmt)
        elseif _is_baseline(stmt)
            baseline_expr = _parse_baseline(stmt)
        elseif _is_assign(stmt, :dose)
            dose_expr = stmt.args[2]
        elseif _is_assign(stmt, :dose_transform)
            dose_transform_expr = stmt.args[2]
        elseif _is_assign(stmt, :reference)
            reference_expr = stmt.args[2]
        else
            error("Unrecognized statement in @doseresponse: $stmt")
        end
    end

    edges_ex = isnothing(edges) ? :(Tuple{Symbol,Symbol,Symbol}[]) : Expr(:vect, edges...)
    targets_ex = isnothing(targets) ? :(Dict{Symbol,Symbol}()) : Expr(:call, :Dict, targets...)

    quote
        LongTails._build_model(
            $edges_ex,
            $targets_ex,
            $baseline_expr,
            $dose_expr,
            $dose_transform_expr,
            $reference_expr,
        )
    end
end

# =============================================================================
# Helpers
# =============================================================================

_is_macro_call(ex, name::Symbol) = ex isa Expr && ex.head == :macrocall && ex.args[1] == Symbol("@", name)
_is_baseline(ex) = ex isa Expr && ex.head == :call && ex.args[1] == :~ && ex.args[2] == :baseline
_is_assign(ex, name::Symbol) = ex isa Expr && ex.head == :(=) && ex.args[1] == name

# =============================================================================
# @dag parser — handles:
#   Dose → CHARM → Genes
#   Dose → CHARM → target(PRNP) && Genes
# =============================================================================

function _parse_dag(stmt::Expr)
    block = _get_macro_block(stmt)
    edges = Expr[]
    targets = Expr[]
    for ex in block.args
        ex isa LineNumberNode && continue
        _is_arrow(ex) || error("@dag expects arrow chains, got: $ex")
        edge, tgt = _parse_edge_with_target(ex)
        push!(edges, edge)
        if !isnothing(tgt)
            push!(targets, tgt)
        end
    end
    edges, isempty(targets) ? nothing : targets
end

_is_arrow(ex) = ex isa Expr && ex.head == :call && ex.args[1] == :→

function _parse_edge_with_target(ex)
    chain = Any[]
    _flatten_arrows!(chain, ex)
    length(chain) >= 3 || error("Arrow chain needs ≥ 3 nodes: $ex")

    from = QuoteNode(chain[1])
    mech = QuoteNode(chain[end-1])

    # Last node: could be Symbol (Genes) or &&(target(X), Genes)
    last_node = chain[end]
    target_pair = nothing

    if last_node isa Symbol
        to = QuoteNode(last_node)
    elseif last_node isa Expr && last_node.head == :&&
        # target(PRNP) && Genes
        lhs = last_node.args[1]
        rhs = last_node.args[2]
        # lhs should be target(GENE)
        if lhs isa Expr && lhs.head == :call && lhs.args[1] == :target
            target_gene = QuoteNode(lhs.args[2])
            mech_sym = chain[end-1]
            target_pair = :($(QuoteNode(mech_sym)) => $target_gene)
            to = QuoteNode(rhs)
        else
            error("Expected target(GENE) && Genes, got: $last_node")
        end
    else
        error("Unexpected last node in arrow chain: $last_node")
    end

    edge = :( ($from, $mech, $to) )
    return edge, target_pair
end

function _flatten_arrows!(out::Vector{Any}, ex)
    if ex isa Symbol
        push!(out, ex)
    elseif ex isa Expr && ex.head == :call && ex.args[1] == :→
        _flatten_arrows!(out, ex.args[2])
        _flatten_arrows!(out, ex.args[3])
    elseif ex isa Expr && (ex.head == :&& || ex.head == :call)
        # Terminal node (e.g., target(PRNP) && Genes) — keep as expression
        push!(out, ex)
    else
        error("Unexpected node in arrow chain: $ex")
    end
end

# =============================================================================
# Baseline parser
# =============================================================================

function _parse_baseline(ex)
    terms = Symbol[]
    _extract_formula_terms!(terms, ex.args[3])
    :(LongTails.BaselineSpec(Symbol[$(QuoteNode.(terms)...)]))
end

function _extract_formula_terms!(out::Vector{Symbol}, ex)
    if ex isa Symbol && ex != :+
        push!(out, ex)
    elseif ex isa Integer
        # intercept (1), skip
    elseif ex isa Expr && ex.head == :call && ex.args[1] == :+
        for a in ex.args[2:end]
            _extract_formula_terms!(out, a)
        end
    end
end

function _get_macro_block(stmt::Expr)
    for a in stmt.args
        a isa LineNumberNode && continue
        a isa Symbol && continue
        if a isa Expr && a.head == :block
            return a
        end
    end
    error("Expected begin...end block in macro: $stmt")
end

# =============================================================================
# Runtime model builder
# =============================================================================

function _build_model(edges, targets, baseline, dose_col, dose_transform, reference)
    bl = isnothing(baseline) ? BaselineSpec() : baseline
    dc = isnothing(dose_col) ? :dose : dose_col
    dt = isnothing(dose_transform) ? identity : dose_transform
    ref = isnothing(reference) ? nothing : reference

    # Build mechanisms from edges (no Sparse/Dense conditions needed —
    # reference construct handles the Dense/Sparse distinction automatically)
    mechanisms = Mechanism[]

    DoseResponseModel(mechanisms, bl, DoseSpec(dc, dt), edges, ref, targets)
end
