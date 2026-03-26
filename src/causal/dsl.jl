# =============================================================================
# @doseresponse DSL macro
# =============================================================================
#
# Syntax:
#
#   model = @doseresponse begin
#       @dag begin
#           Dose → CHARM → Genes
#           Dose → Toxicity → Genes
#       end
#
#       @conditions begin
#           Sparse(:CHARM, :construct, [:PRNP173, :PRNP174])
#           Dense(:Toxicity, :construct, [:PRNP173, :PRNP174, :PRNP183])
#       end
#
#       baseline ~ 1 + batch + cell_line
#       dose = :MOI
#       dose_transform = x -> log2(x + 1)
#   end
#
# Minimal (no DAG, no conditions — just spike-and-slab):
#
#   model = @doseresponse begin
#       dose = :MOI
#       dose_transform = x -> log2(x + 1)
#   end

macro doseresponse(block)
    return esc(_parse_doseresponse(block))
end

function _parse_doseresponse(block::Expr)
    block.head == :block || error("@doseresponse requires a begin...end block")

    edges = nothing
    conditions = nothing
    baseline_expr = nothing
    dose_expr = nothing
    dose_transform_expr = nothing

    for stmt in block.args
        stmt isa LineNumberNode && continue

        if _is_macro_call(stmt, :dag)
            edges = _parse_dag(stmt)
        elseif _is_macro_call(stmt, :conditions)
            conditions = _parse_conditions(stmt)
        elseif _is_baseline(stmt)
            baseline_expr = _parse_baseline(stmt)
        elseif _is_assign(stmt, :dose)
            dose_expr = stmt.args[2]
        elseif _is_assign(stmt, :dose_transform)
            dose_transform_expr = stmt.args[2]
        else
            error("Unrecognized statement in @doseresponse: $stmt")
        end
    end

    quote
        LongTails._build_model(
            $(isnothing(edges) ? :(Tuple{Symbol,Symbol,Symbol}[]) : Expr(:vect, edges...)),
            $(isnothing(conditions) ? :(Tuple{Symbol,Symbol,Symbol,Vector{Symbol}}[]) : Expr(:vect, conditions...)),
            $baseline_expr,
            $dose_expr,
            $dose_transform_expr,
        )
    end
end

# =============================================================================
# Detectors
# =============================================================================

function _is_macro_call(ex, name::Symbol)
    ex isa Expr && ex.head == :macrocall && ex.args[1] == Symbol("@", name)
end

_is_baseline(ex) = ex isa Expr && ex.head == :call && ex.args[1] == :~ && ex.args[2] == :baseline
_is_assign(ex, name::Symbol) = ex isa Expr && ex.head == :(=) && ex.args[1] == name

# =============================================================================
# @dag parser
# =============================================================================

function _parse_dag(stmt::Expr)
    block = _get_macro_block(stmt)
    edges = Expr[]
    for ex in block.args
        ex isa LineNumberNode && continue
        _is_arrow(ex) || error("@dag expects arrow chains, got: $ex")
        push!(edges, _parse_edge(ex))
    end
    edges
end

_is_arrow(ex) = ex isa Expr && ex.head == :call && ex.args[1] == :→

function _parse_edge(ex)
    chain = Symbol[]
    _flatten_arrows!(chain, ex)
    length(chain) >= 3 || error("Arrow chain needs ≥ 3 nodes: $ex")
    from = QuoteNode(chain[1])
    mech = QuoteNode(chain[end-1])
    to = QuoteNode(chain[end])
    :( ($from, $mech, $to) )
end

function _flatten_arrows!(out::Vector{Symbol}, ex)
    if ex isa Symbol
        push!(out, ex)
    elseif ex isa Expr && ex.head == :call && ex.args[1] == :→
        _flatten_arrows!(out, ex.args[2])
        _flatten_arrows!(out, ex.args[3])
    else
        error("Unexpected node in arrow chain: $ex")
    end
end

# =============================================================================
# @conditions parser — function-call syntax
#   Sparse(:CHARM, :construct, [:PRNP173, :PRNP174])
#   Dense(:Toxicity, :construct, [:PRNP173, :PRNP174, :PRNP183])
# =============================================================================

function _parse_conditions(stmt::Expr)
    block = _get_macro_block(stmt)
    conditions = Expr[]
    for ex in block.args
        ex isa LineNumberNode && continue
        push!(conditions, _parse_condition_call(ex))
    end
    conditions
end

function _parse_condition_call(ex)
    # ex should be: Sparse(:NAME, :covar, [:L1, :L2, ...]) or Dense(...)
    ex isa Expr && ex.head == :call || error("Expected Sparse(...) or Dense(...), got: $ex")
    func = ex.args[1]
    func ∈ (:Sparse, :Dense) || error("Expected Sparse or Dense, got: $func")

    length(ex.args) >= 4 || error("$func needs at least 3 args: name, covariate, levels")
    name_arg = ex.args[2]   # :CHARM
    covar_arg = ex.args[3]  # :construct
    levels_arg = ex.args[4] # [:PRNP173, :PRNP174]

    sparsity = func == :Sparse ? :(LongTails.Sparse()) : :(LongTails.Dense())

    :( ($name_arg, $sparsity, $covar_arg, Symbol.($levels_arg)) )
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

# =============================================================================
# Utility
# =============================================================================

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

function _build_model(edges, conditions, baseline, dose_col, dose_transform)
    mechanisms = Mechanism[]
    for cond in conditions
        name, sparsity, covar, levels = cond
        active_in = Dict{Symbol, Vector{Symbol}}(covar => levels)
        push!(mechanisms, Mechanism(name, sparsity; active_in=active_in))
    end

    bl = isnothing(baseline) ? BaselineSpec() : baseline
    dc = isnothing(dose_col) ? :dose : dose_col
    dt = isnothing(dose_transform) ? identity : dose_transform

    DoseResponseModel(mechanisms, bl, DoseSpec(dc, dt), edges)
end
