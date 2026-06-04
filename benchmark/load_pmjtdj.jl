# Shared data loading for PMJTDJ benchmark scripts

const DATA_DIR = joinpath(dirname(@__DIR__), "..", "u19_rnaseq", "data")
const ANALYSIS_DIR = joinpath(dirname(@__DIR__), "..", "u19_rnaseq", "analysis", "dose_response")

function load_lut()
    lut_path = joinpath(DATA_DIR, "20260307_LUTDan_SVG_PMJTDJ (1).csv")
    samples = Dict{Int, NamedTuple{(:name, :construct, :moi, :batch), Tuple{String, String, Int, String}}}()
    for line in readlines(lut_path)[2:end]
        parts = split(line, ',')
        num = parse(Int, replace(parts[1], "#" => ""))
        num > 108 && continue
        m = match(r"^([^_]+)_(PRNP\d+)_([^_]+)_(B\d+)_(R\d+)$", parts[2])
        isnothing(m) && continue
        moi_str = m.captures[3]
        moi = moi_str == "0k" ? 0 : moi_str == "0.5k" ? 500 : parse(Int, replace(moi_str, "k" => "")) * 1000
        samples[num] = (name=parts[2], construct=String(m.captures[2]), moi=moi, batch=String(m.captures[4]))
    end
    return samples
end

function load_expression()
    expr_path = joinpath(DATA_DIR, "PMJTDJ_results", "PMJTDJ-expression-matrix.tsv")
    println("Loading $expr_path...")
    lines = readlines(expr_path)
    header = split(lines[1], '\t')
    count_cols = Int[]; col_nums = Int[]
    for (i, h) in enumerate(header)
        m = match(r"PMJTDJ_(\d+)_count", h)
        !isnothing(m) && (push!(count_cols, i); push!(col_nums, parse(Int, m.captures[1])))
    end
    gene_ids = [split(l, '\t')[1] for l in lines[2:end]]
    gene_names = [split(l, '\t')[2] for l in lines[2:end]]
    return gene_ids, gene_names, count_cols, col_nums, lines
end

function load_dispersions()
    # Prefer categorical-dose dispersions (replicate-only variance)
    new_path = joinpath(dirname(@__DIR__), "benchmark", "pmjtdj_deseq2_dispersions.csv")
    if isfile(new_path)
        println("Loading dispersions: $new_path")
        disp = Dict{String, Float64}()
        for line in readlines(new_path)[2:end]
            parts = split(replace(line, "\"" => ""), ',')
            length(parts) >= 3 || continue
            v = tryparse(Float64, parts[3])
            !isnothing(v) && isfinite(v) && (disp[parts[1]] = v)
        end
        return disp
    end
    # Fallback: old dispersions
    path = joinpath(ANALYSIS_DIR, "pmjtdj_dispersions.csv")
    disp = Dict{String, Float64}()
    for line in readlines(path)[2:end]
        parts = split(replace(line, "\"" => ""), ',')
        disp[parts[1]] = parse(Float64, parts[3])
    end
    return disp
end

function build_count_matrix(nums, col_nums, count_cols, lines)
    n_genes = length(lines) - 1
    num_to_colidx = Dict(col_nums[i] => count_cols[i] for i in 1:length(col_nums))
    K = zeros(Float64, length(nums), n_genes)
    for (si, num) in enumerate(nums)
        colidx = num_to_colidx[num]
        for (gi, line) in enumerate(lines[2:end])
            K[si, gi] = round(parse(Float64, split(line, '\t')[colidx]))
        end
    end
    return K
end
