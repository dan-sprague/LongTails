# =============================================================================
# Generic data loading for CHARM analysis
# =============================================================================

"""
    load_charm_data(count_path, meta_path;
                    active_construct, ref_construct, dose_column,
                    gene_id_column="gene_id", gene_name_column="gene_name",
                    min_count=10, min_samples=6)

Load and preprocess count matrix + metadata for CHARM analysis.

Arguments:
- count_path: path to TSV count matrix (genes × samples)
- meta_path: path to CSV sample metadata
- active_construct: name of active construct (e.g., "PRNP173")
- ref_construct: name of reference construct (e.g., "PRNP183")
- dose_column: column name in metadata containing dose/MOI values
- min_count: minimum count threshold for gene filtering
- min_samples: minimum number of samples above threshold

Returns CharmData.
"""
function load_charm_data(count_path::String, meta_path::String;
                         active_construct::String,
                         ref_construct::String,
                         dose_column::String,
                         construct_column::String="construct",
                         gene_id_column::String="gene_id",
                         gene_name_column::String="gene_name",
                         min_count::Int=10,
                         min_samples::Int=6,
                         dispersion_path::Union{String, Nothing}=nothing)
    # Read count matrix
    count_lines = readlines(count_path)
    header = split(count_lines[1], '\t')

    gene_ids = String[]
    gene_names = String[]
    id_col = findfirst(==(gene_id_column), header)
    name_col = findfirst(==(gene_name_column), header)

    # Detect count columns (numeric columns after gene info)
    sample_cols = Int[]
    sample_names = String[]
    for (i, h) in enumerate(header)
        i == id_col && continue
        i == name_col && continue
        push!(sample_cols, i)
        push!(sample_names, String(h))
    end

    # Parse gene info
    for line in count_lines[2:end]
        parts = split(line, '\t')
        push!(gene_ids, String(parts[id_col]))
        push!(gene_names, name_col !== nothing ? String(parts[name_col]) : String(parts[id_col]))
    end
    n_genes = length(gene_ids)

    # Read metadata
    meta_lines = readlines(meta_path)
    meta_header = split(meta_lines[1], ',')
    construct_col_idx = findfirst(==(construct_column), meta_header)
    dose_col_idx = findfirst(==(dose_column), meta_header)
    sample_col_idx = 1  # assume first column is sample ID

    sample_meta = Dict{String, NamedTuple{(:construct, :dose), Tuple{String, Float64}}}()
    for line in meta_lines[2:end]
        parts = split(line, ',')
        sid = strip(parts[sample_col_idx], '"')
        construct = strip(parts[construct_col_idx], '"')
        dose = parse(Float64, parts[dose_col_idx])
        sample_meta[sid] = (construct=construct, dose=dose)
    end

    # Split samples into active and reference
    act_cols = Int[]
    ref_cols = Int[]
    doses_act = Float64[]
    doses_ref = Float64[]

    for (i, sname) in enumerate(sample_names)
        info = get(sample_meta, sname, nothing)
        info === nothing && continue
        if info.construct == active_construct
            push!(act_cols, sample_cols[i])
            push!(doses_act, info.dose)
        elseif info.construct == ref_construct
            push!(ref_cols, sample_cols[i])
            push!(doses_ref, info.dose)
        end
    end

    ns_act = length(act_cols)
    ns_ref = length(ref_cols)

    # Build count matrices
    K_act = Matrix{Float64}(undef, ns_act, n_genes)
    K_ref = Matrix{Float64}(undef, ns_ref, n_genes)

    for (gi, line) in enumerate(count_lines[2:end])
        parts = split(line, '\t')
        for (si, ci) in enumerate(act_cols)
            K_act[si, gi] = round(parse(Float64, parts[ci]))
        end
        for (si, ci) in enumerate(ref_cols)
            K_ref[si, gi] = round(parse(Float64, parts[ci]))
        end
    end

    # Size factors
    sf_act = estimate_size_factors(round.(Int, K_act))
    sf_ref = estimate_size_factors(round.(Int, K_ref))

    # Dose groups
    unique_doses = sort(unique(doses_act))
    logdoses = log2.(unique_doses .+ 1.0)
    dose_groups_act = [findall(doses_act .== d) for d in unique_doses]
    dose_groups_ref = [findall(doses_ref .== d) for d in unique_doses]
    n_reps = length(dose_groups_act[1])

    # Gene filtering
    ctrl_idx = findall(doses_act .== minimum(unique_doses))
    fi = Int[]
    for j in 1:n_genes
        ct = count(K_act[i, j] >= min_count for i in 1:ns_act)
        ct >= min_samples && push!(fi, j)
    end

    # Dispersions
    dispersions = if dispersion_path !== nothing
        _load_dispersions(dispersion_path, gene_ids, fi)
    else
        fill(0.1, length(fi))  # default; user should provide
    end

    CharmData(K_act, K_ref, sf_act, sf_ref, doses_act, doses_ref,
              unique_doses, logdoses, dose_groups_act, dose_groups_ref,
              gene_ids, gene_names, fi, dispersions, n_reps)
end

function _load_dispersions(path::String, gene_ids::Vector{String}, fi::Vector{Int})
    disp = Dict{String, Float64}()
    for line in readlines(path)[2:end]
        parts = split(replace(line, "\"" => ""), ',')
        length(parts) >= 3 || continue
        v = tryparse(Float64, parts[3])
        v !== nothing && isfinite(v) && (disp[parts[1]] = v)
    end
    Float64[get(disp, gene_ids[fi[idx]], 0.1) for idx in 1:length(fi)]
end
