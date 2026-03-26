# =============================================================================
# Spike-and-slab fit with optional reference subtraction.
#
# Two modes:
#   1. Simple: no conditions → single spike-and-slab, auto-K via screen
#   2. Causal: Dense/Sparse conditions → reference subtraction + spike-and-slab
#
# Dense components are estimated from the reference construct and subtracted.
# Sparse components are discovered via hierarchical EM on the residual.
# =============================================================================

using Base.Threads: @threads, nthreads, threadid

# =============================================================================
# Result
# =============================================================================

struct FitResult
    pips::Matrix{Float64}
    gene_params::Vector{Matrix{Float64}}
    hypers::Vector{Vector{Float64}}
    pi_estimates::Vector{Float64}
    dispersions::Vector{Float64}
    size_factors::Vector{Float64}
    base_means::Vector{Float64}
    gene_mask::BitVector
    log_doses::Vector{Float64}
    null_lls::Vector{Float64}
    component_lls::Vector{Vector{Float64}}
    n_components::Int
    bic::Float64
end

function Base.show(io::IO, r::FitResult)
    n_genes = size(r.pips, 1)
    n_pass = sum(r.gene_mask)
    println(io, "FitResult ($n_pass / $n_genes genes, $(r.n_components) components, BIC=$(round(r.bic, digits=1)))")
    for k in 1:r.n_components
        n_sig = count(>(0.5), r.pips[:, k])
        ec50 = 2^r.hypers[k][1] - 1
        hill = exp(r.hypers[k][3])
        @printf(io, "  Component %d: PIP>0.5=%d, π̂=%.5f, EC50≈%.0f, Hill≈%.2f\n",
                k, n_sig, r.pi_estimates[k], ec50, hill)
    end
end

# =============================================================================
# Main fit
# =============================================================================

function fit(model::DoseResponseModel, counts::Matrix{<:Real}, design;
             gene_names::Union{Nothing, Vector{String}}=nothing,
             dispersions::Union{Nothing, Vector{Float64}}=nothing,
             size_factors::Union{Nothing, Vector{Float64}}=nothing,
             max_components::Int=5,
             n_em::Int=5, n_lbfgs::Int=50, min_count::Float64=10.0)

    n_samples, n_genes = size(counts)
    K_counts = Float64.(counts)

    dose_raw = _get_column(design, model.dose.column)
    log_doses = Float64[model.dose.transform(d) for d in dose_raw]

    X = _build_design_matrix(design, model.baseline.terms, n_samples)
    P = size(X, 2)

    sf = isnothing(size_factors) ? estimate_size_factors(round.(Int, K_counts)) : size_factors
    if isnothing(dispersions)
        disp_result = estimate_dispersions(K_counts, X, sf)
        α = disp_result.α_final
    else
        α = dispersions
    end

    baseMeans = Float64[sum(K_counts[i, j] / sf[i] for i in 1:n_samples) / n_samples for j in 1:n_genes]
    gene_mask = baseMeans .>= min_count
    n_pass = sum(gene_mask)
    println("Genes passing filter: $n_pass / $n_genes")

    # --- Identify sparse and dense mechanisms ---
    sparse_mechs = [m for m in model.mechanisms if m.sparsity isa Sparse]
    dense_mechs = [m for m in model.mechanisms if m.sparsity isa Dense]

    # --- Reference subtraction for dense components ---
    # Build per-gene per-sample log reference means from the control construct
    log_ref_means = nothing
    sparse_sample_mask = trues(n_samples)  # which samples to use for sparse fit

    if !isempty(dense_mechs)
        println("\n--- Reference subtraction ---")
        ref_mask = _find_reference_samples(design, dense_mechs, sparse_mechs)
        n_ref = sum(ref_mask)
        println("  Reference samples: $n_ref (construct present in Dense but not Sparse)")

        # Sparse samples = samples where sparse mechanisms are active
        sparse_sample_mask = .!ref_mask
        if !isempty(sparse_mechs)
            for sm in sparse_mechs
                for (covar, levels) in sm.active_in
                    col = Symbol.(_get_column(design, covar))
                    for i in 1:n_samples
                        if col[i] ∉ levels
                            sparse_sample_mask[i] = false
                        end
                    end
                end
            end
        end
        n_sparse = sum(sparse_sample_mask)
        println("  Sparse samples: $n_sparse")

        # Compute per-gene per-dose reference means from control construct
        unique_doses = sort(unique(log_doses))
        log_ref = zeros(n_genes, n_samples)

        for j in 1:n_genes
            gene_mask[j] || continue
            # Mean normalized expression at each dose from reference samples
            dose_means = Dict{Float64, Float64}()
            for d in unique_doses
                s = 0.0; n = 0
                for i in 1:n_samples
                    if ref_mask[i] && abs(log_doses[i] - d) < 0.01
                        s += K_counts[i, j] / sf[i]
                        n += 1
                    end
                end
                dose_means[d] = n > 0 ? max(s / n, 0.1) : max(baseMeans[j], 0.1)
            end
            # Map each sample to its dose's reference mean
            for i in 1:n_samples
                d = log_doses[i]
                closest = argmin(abs.(unique_doses .- d))
                log_ref[j, i] = log(dose_means[unique_doses[closest]])
            end
        end
        log_ref_means = log_ref
    end

    # --- Extract sparse-only data ---
    sparse_idx = findall(sparse_sample_mask)
    n_sparse_samples = length(sparse_idx)

    if n_sparse_samples == 0
        # No sparse mechanism — just return dispersions
        error("No samples available for sparse component fitting")
    end

    K_sparse = K_counts[sparse_idx, :]
    sf_sparse = sf[sparse_idx]
    ld_sparse = log_doses[sparse_idx]
    X_sparse = X[sparse_idx, :]

    # --- Null model for sparse samples ---
    # With reference: null = log(ref) + offset + slope * log_dose
    #   slope absorbs linear construct drift / imperfect subtraction
    #   slope prior estimated empirically from all genes (DESeq2-style)
    # Without reference: null = constant mean
    null_lls = Vector{Float64}(undef, n_genes)

    if !isnothing(log_ref_means)
        # Step 1: Fit offset + slope to ALL genes → estimate slope prior from data
        all_slopes = Vector{Float64}(undef, n_genes)
        all_offsets = Vector{Float64}(undef, n_genes)
        n_s = n_sparse_samples

        for j in 1:n_genes
            if !gene_mask[j]
                all_slopes[j] = 0.0; all_offsets[j] = 0.0; continue
            end
            counts_j = K_sparse[:, j]
            ref_j = log_ref_means[j, sparse_idx]

            sx = 0.0; sy = 0.0; sxx = 0.0; sxy = 0.0
            for i in 1:n_s
                yi = log(max(counts_j[i] / sf_sparse[i], 0.5)) - ref_j[i]
                xi = ld_sparse[i]
                sx += xi; sy += yi; sxx += xi * xi; sxy += xi * yi
            end
            denom = n_s * sxx - sx * sx
            if abs(denom) > 1e-10
                all_slopes[j] = (n_s * sxy - sx * sy) / denom
                all_offsets[j] = (sy - all_slopes[j] * sx) / n_s
            else
                all_slopes[j] = 0.0
                all_offsets[j] = sy / n_s
            end
        end

        # Step 2: Estimate slope prior from the bulk of the distribution
        # Use MAD (robust to outliers from real dose-responsive genes)
        valid_slopes = [all_slopes[j] for j in 1:n_genes if gene_mask[j]]
        med_slope = _median(valid_slopes)
        abs_devs = [abs(s - med_slope) for s in valid_slopes]
        mad_slope = _median(abs_devs) * 1.4826  # MAD → σ estimate
        σ_slope = max(mad_slope, 0.01)  # floor to prevent degenerate prior

        @printf("  Slope prior: σ = %.4f (median = %.4f, MAD-σ = %.4f)\n",
                σ_slope, med_slope, mad_slope)

        # Step 3: Compute null LL with empirical slope prior
        @threads for j in 1:n_genes
            gene_mask[j] || (null_lls[j] = -Inf; continue)
            counts_j = K_sparse[:, j]
            ref_j = log_ref_means[j, sparse_idx]

            offset = all_offsets[j]
            slope = all_slopes[j]

            ll = 0.0
            for i in 1:n_s
                μ = max(exp(ref_j[i] + offset + slope * ld_sparse[i]) * sf_sparse[i], 1e-10)
                ll += nb_logpmf(counts_j[i], μ, α[j])
            end
            # Empirical prior penalty on slope
            ll += -0.5 * ((slope - med_slope) / σ_slope)^2
            null_lls[j] = ll
        end
    else
        @threads for j in 1:n_genes
            gene_mask[j] || (null_lls[j] = -Inf; continue)
            null_lls[j] = null_loglik(K_sparse[:, j], sf_sparse, 1.0 / max(α[j], 1e-8))
        end
    end

    # --- Screen and auto-K for sparse components ---
    println("\n--- Per-gene sigmoid screen ---")
    screen = _screen_genes(K_sparse, X_sparse, ld_sparse, sf_sparse, α, gene_mask, null_lls,
                            n_sparse_samples, n_genes, P, n_lbfgs, log_ref_means, sparse_idx)

    n_hit = count(screen.is_hit)
    println("  $(n_hit) / $n_pass genes pass sigmoid BIC screen")

    init_hypers = _cluster_screen_hits(screen, max_components)
    K_init = length(init_hypers)
    println("  Clustering → K=$K_init component(s)")
    for (k, h) in enumerate(init_hypers)
        @printf("    Component %d: EC50≈%.0f, Hill≈%.2f (n=%d)\n",
                k, 2^h[1]-1, exp(h[3]), round(Int, h[5]))
    end

    # --- Fit candidates around K_init ---
    candidates = Int[]
    K_init > 1 && push!(candidates, K_init - 1)
    push!(candidates, K_init)
    K_init < max_components && push!(candidates, K_init + 1)

    best_result = nothing
    best_bic = Inf

    for K_try in candidates
        hypers_try = [h[1:4] for h in init_hypers[1:min(K_try, length(init_hypers))]]
        while length(hypers_try) < K_try
            h = copy(hypers_try[end]); h[1] += 2.0; push!(hypers_try, h)
        end

        println("\n--- Fitting K=$K_try ---")
        result = _fit_k_components(K_sparse, X_sparse, ld_sparse, sf_sparse, α,
                                    gene_mask, null_lls, hypers_try, n_em, n_lbfgs,
                                    n_sparse_samples, n_genes, P,
                                    log_ref_means, sparse_idx)
        println(@sprintf("  K=%d BIC=%.1f", K_try, result.bic))

        if result.bic < best_bic
            best_result = result
            best_bic = result.bic
        end
    end

    println(@sprintf("\n  Best: K=%d (BIC=%.1f)", best_result.n_components, best_bic))
    return best_result
end

# =============================================================================
# Find reference samples (in Dense but not in any Sparse)
# =============================================================================

function _find_reference_samples(design, dense_mechs, sparse_mechs)
    n = length(first(values(design isa NamedTuple ? pairs(design) : design)))
    mask = trues(n)

    # Must be in some dense mechanism's active set
    has_dense = falses(n)
    for dm in dense_mechs
        for (covar, levels) in dm.active_in
            col = Symbol.(_get_column(design, covar))
            for i in 1:n
                if col[i] ∈ levels
                    has_dense[i] = true
                end
            end
        end
    end
    mask .&= has_dense

    # Must NOT be in any sparse mechanism's active set
    for sm in sparse_mechs
        for (covar, levels) in sm.active_in
            col = Symbol.(_get_column(design, covar))
            for i in 1:n
                if col[i] ∈ levels
                    mask[i] = false
                end
            end
        end
    end

    return mask
end

# =============================================================================
# Per-gene screen (with optional reference baseline)
# =============================================================================

struct ScreenResult
    is_hit::BitVector
    fit_ec50::Vector{Float64}
    fit_loghill::Vector{Float64}
    fit_emax::Vector{Float64}
    delta_bic::Vector{Float64}
end

function _screen_genes(K_counts, X, log_doses, sf, α, gene_mask, null_lls,
                        n_samples, n_genes, P, n_lbfgs,
                        log_ref_means, sparse_idx)
    active_masks = [trues(n_samples)]
    n_params = param_length(P, 1)
    max_threads = max(nthreads(), Threads.maxthreadid())
    workspaces = [LBFGSWorkspace(n_params, 5) for _ in 1:max_threads]

    wide_hypers = reshape(Float64[_median(log_doses), 5.0, 0.0, 2.0], 1, 4)

    fit_ec50 = zeros(n_genes)
    fit_loghill = zeros(n_genes)
    fit_emax = zeros(n_genes)
    sig_lls = fill(-Inf, n_genes)

    @threads for j in 1:n_genes
        gene_mask[j] || continue
        tid = threadid()
        ws = workspaces[tid]

        counts_j = K_counts[:, j]
        ϕ = 1.0 / max(α[j], 1e-8)

        # If reference available, replace intercept column with log reference
        X_fit = if !isnothing(log_ref_means)
            Xj = copy(X)
            ref_j = log_ref_means[j, sparse_idx]
            for i in 1:n_samples
                Xj[i, 1] = ref_j[i]
            end
            Xj
        else
            X
        end

        x = zeros(n_params)
        x[1] = log(max(sum(counts_j[i] / sf[i] for i in 1:n_samples) / n_samples, 0.1))

        fg! = (g, p) -> gene_neglogpost_fg!(true, g, p, counts_j, X_fit, log_doses, sf, ϕ,
                                             wide_hypers, active_masks)
        lbfgs!(fg!, x, ws; maxiter=n_lbfgs, gtol=1e-4)

        fit_ec50[j] = wide_hypers[1] + wide_hypers[2] * x[P + 2]
        fit_loghill[j] = wide_hypers[3] + wide_hypers[4] * x[P + 3]
        fit_emax[j] = x[P + 1]
        sig_lls[j] = sigmoid_data_loglik(x, counts_j, X_fit, log_doses, sf, ϕ,
                                          wide_hypers, active_masks)
    end

    bic_penalty = 3.0 * log(n_samples)
    delta_bic = zeros(n_genes)
    is_hit = falses(n_genes)
    for j in 1:n_genes
        gene_mask[j] || continue
        delta_bic[j] = -2.0 * (null_lls[j] - sig_lls[j]) - bic_penalty
        is_hit[j] = delta_bic[j] > 0
    end

    ScreenResult(is_hit, fit_ec50, fit_loghill, fit_emax, delta_bic)
end

# =============================================================================
# Cluster screen hits via 1D k-means on EC50
# =============================================================================

function _cluster_screen_hits(screen::ScreenResult, max_k::Int)
    hit_idx = findall(screen.is_hit)
    n_hits = length(hit_idx)

    if n_hits < 3
        med = n_hits > 0 ? _median(screen.fit_ec50[hit_idx]) : 10.0
        return [Float64[med, 1.0, 0.0, 0.3, Float64(max(n_hits, 1))]]
    end

    ec50s = screen.fit_ec50[hit_idx]
    loghills = screen.fit_loghill[hit_idx]

    best_k = 1
    best_bic = Inf
    all_assignments = Vector{Vector{Int}}()

    for k_try in 1:min(max_k, n_hits)
        assignments, _ = _kmeans_1d(ec50s, k_try)
        push!(all_assignments, assignments)

        ll = 0.0
        for c in 1:k_try
            members = findall(==(c), assignments)
            isempty(members) && continue
            vals = ec50s[members]
            μ = sum(vals) / length(vals)
            σ² = max(sum((v - μ)^2 for v in vals) / length(vals), 0.01)
            for v in vals
                ll += -0.5 * log(2π * σ²) - 0.5 * (v - μ)^2 / σ²
            end
        end
        cluster_bic = -2.0 * ll + k_try * 2.0 * log(n_hits)
        @printf("    K=%d cluster BIC=%.1f\n", k_try, cluster_bic)
        if cluster_bic < best_bic
            best_bic = cluster_bic
            best_k = k_try
        end
    end

    assignments = all_assignments[best_k]
    hypers_list = Vector{Float64}[]
    for c in 1:best_k
        members = findall(==(c), assignments)
        isempty(members) && continue
        mu_ec50 = sum(ec50s[members]) / length(members)
        sig_ec50 = clamp(_std(ec50s[members]), 0.2, 3.0)
        mu_lh = sum(loghills[members]) / length(members)
        sig_lh = clamp(_std(loghills[members]), 0.1, 1.5)
        push!(hypers_list, Float64[mu_ec50, sig_ec50, mu_lh, sig_lh, Float64(length(members))])
    end
    sort!(hypers_list, by=h -> h[1])
    return hypers_list
end

function _kmeans_1d(x::Vector{Float64}, k::Int; maxiter::Int=50)
    n = length(x)
    sorted = sort(x)
    centers = Float64[sorted[max(1, round(Int, (i - 0.5) / k * n))] for i in 1:k]
    assignments = zeros(Int, n)
    for iter in 1:maxiter
        changed = false
        for i in 1:n
            best_c = argmin(abs(x[i] - centers[c]) for c in 1:k)
            if assignments[i] != best_c; assignments[i] = best_c; changed = true; end
        end
        !changed && break
        for c in 1:k
            m = findall(==(c), assignments)
            !isempty(m) && (centers[c] = sum(x[m]) / length(m))
        end
    end
    return assignments, centers
end

_std(x) = (n = length(x); n <= 1 ? 0.0 : (m = sum(x)/n; sqrt(sum((xi-m)^2 for xi in x)/(n-1))))

# =============================================================================
# Core EM for K components (with optional reference baseline)
# =============================================================================

function _fit_k_components(K_counts, X, log_doses, sf, α, gene_mask, null_lls,
                            init_hypers, n_em, n_lbfgs, n_samples, n_genes, P,
                            log_ref_means, sparse_idx)
    K_comp = length(init_hypers)
    active_masks = [trues(n_samples)]
    n_params = param_length(P, 1)
    bic_penalty = 0.5 * 3.0 * log(n_samples)
    n_pass = sum(gene_mask)

    hypers_all = [copy(h) for h in init_hypers]
    π_est = fill(0.01, K_comp)

    gene_params_all = [zeros(n_genes, n_params) for _ in 1:K_comp]
    for k in 1:K_comp, j in 1:n_genes
        gene_params_all[k][j, 1] = log(max(sum(K_counts[i, j] / sf[i] for i in 1:n_samples) / n_samples, 0.1))
    end

    comp_lls = [fill(-Inf, n_genes) for _ in 1:K_comp]
    pips = zeros(n_genes, K_comp)

    max_threads = max(nthreads(), Threads.maxthreadid())
    workspaces = [LBFGSWorkspace(n_params, 5) for _ in 1:max_threads]

    for em_iter in 1:n_em
        for k in 1:K_comp
            hypers_mat_k = reshape(hypers_all[k], 1, 4)
            @threads for j in 1:n_genes
                gene_mask[j] || continue
                tid = threadid()
                ws = workspaces[tid]
                x = gene_params_all[k][j, :]
                counts_j = K_counts[:, j]
                ϕ = 1.0 / max(α[j], 1e-8)

                # Reference baseline if available
                X_fit = if !isnothing(log_ref_means)
                    Xj = copy(X)
                    ref_j = log_ref_means[j, sparse_idx]
                    for i in 1:n_samples; Xj[i, 1] = ref_j[i]; end
                    Xj
                else
                    X
                end

                fg! = (g, p) -> gene_neglogpost_fg!(true, g, p, counts_j, X_fit, log_doses, sf, ϕ,
                                                     hypers_mat_k, active_masks)
                lbfgs!(fg!, x, ws; maxiter=n_lbfgs, gtol=1e-4)
                gene_params_all[k][j, :] .= x
                comp_lls[k][j] = sigmoid_data_loglik(x, counts_j, X_fit, log_doses, sf, ϕ,
                                                      hypers_mat_k, active_masks)
            end
        end

        # PIPs
        for j in 1:n_genes
            gene_mask[j] || continue
            log_ws = Vector{Float64}(undef, K_comp + 1)
            log_ws[1] = log(max(1.0 - sum(π_est), 1e-30)) + null_lls[j]
            for k in 1:K_comp
                log_ws[k+1] = log(max(π_est[k], 1e-30)) + comp_lls[k][j] - bic_penalty
            end
            mx = maximum(log_ws)
            ld = mx + log(sum(exp(lw - mx) for lw in log_ws))
            for k in 1:K_comp; pips[j, k] = exp(log_ws[k+1] - ld); end
        end

        # M-step
        for k in 1:K_comp
            wt = 0.0; me = 0.0; mh = 0.0
            for j in 1:n_genes
                gene_mask[j] || continue
                w = pips[j, k]; wt += w
                me += w * (hypers_all[k][1] + hypers_all[k][2] * gene_params_all[k][j, P+2])
                mh += w * (hypers_all[k][3] + hypers_all[k][4] * gene_params_all[k][j, P+3])
            end
            wt = max(wt, 1e-10)
            nme = me/wt; nmh = mh/wt
            ve = 0.0; vh = 0.0
            for j in 1:n_genes
                gene_mask[j] || continue
                w = pips[j, k]/wt
                ve += w * (hypers_all[k][1] + hypers_all[k][2]*gene_params_all[k][j, P+2] - nme)^2
                vh += w * (hypers_all[k][3] + hypers_all[k][4]*gene_params_all[k][j, P+3] - nmh)^2
            end
            nse = clamp(sqrt(ve), 0.2, 3.0); nsh = clamp(sqrt(vh), 0.1, 1.5)
            for j in 1:n_genes
                gene_mask[j] || continue
                oe = hypers_all[k][1] + hypers_all[k][2]*gene_params_all[k][j, P+2]
                oh = hypers_all[k][3] + hypers_all[k][4]*gene_params_all[k][j, P+3]
                gene_params_all[k][j, P+2] = (oe - nme)/nse
                gene_params_all[k][j, P+3] = (oh - nmh)/nsh
            end
            hypers_all[k] = [nme, nse, nmh, nsh]
            π_est[k] = clamp((wt + 1.0) / (n_pass + n_pass + 1.0), 1e-6, 0.5)
        end

        for k in 1:K_comp
            nsig = count(j -> gene_mask[j] && pips[j, k] > 0.5, 1:n_genes)
            @printf("  EM %d/%d comp %d: EC50≈%.0f Hill≈%.2f π=%.5f PIP>0.5: %d\n",
                    em_iter, n_em, k, 2^hypers_all[k][1]-1, exp(hypers_all[k][3]), π_est[k], nsig)
        end
    end

    # BIC
    total_ll = 0.0
    for j in 1:n_genes
        gene_mask[j] || continue
        log_ws = Vector{Float64}(undef, K_comp + 1)
        log_ws[1] = log(max(1.0 - sum(π_est), 1e-30)) + null_lls[j]
        for k in 1:K_comp; log_ws[k+1] = log(max(π_est[k], 1e-30)) + comp_lls[k][j]; end
        mx = maximum(log_ws)
        total_ll += mx + log(sum(exp(lw - mx) for lw in log_ws))
    end
    bic_val = -2.0 * total_ll + K_comp * 5.0 * log(n_pass)

    bm = Float64[sum(K_counts[i, j] / sf[i] for i in 1:n_samples) / n_samples for j in 1:n_genes]
    unique_doses = sort(unique(log_doses))

    FitResult(pips, gene_params_all, hypers_all, π_est, α, sf, bm,
              gene_mask, unique_doses, null_lls, comp_lls, K_comp, bic_val)
end

# =============================================================================
# Helpers
# =============================================================================

function _get_column(data, name::Symbol)
    data isa NamedTuple ? getfield(data, name) :
    data isa AbstractDict ? data[name] :
    error("design must be NamedTuple or Dict")
end

function _build_design_matrix(design, terms::Vector{Symbol}, n_samples::Int)
    cols = Vector{Float64}[ones(n_samples)]
    for term in terms
        col = _get_column(design, term)
        if eltype(col) <: Number
            push!(cols, Float64.(col))
        else
            for lev in sort(unique(col))[2:end]
                push!(cols, Float64[c == lev ? 1.0 : 0.0 for c in col])
            end
        end
    end
    hcat(cols...)
end
