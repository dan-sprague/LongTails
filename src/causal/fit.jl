# =============================================================================
# fit(model, counts, design) — multi-component spike-and-slab
#
# 1. Preprocessing: separate ref/active, sf, dispersions, filter
# 2. Target anchor: EC50/Hill from target gene ratio crossing
# 3. Null fit: MOM offset (closed-form), compute null LLs
# 4. EM: L-BFGS E-step, BIC-penalized PIPs, hierarchical M-step
# 5. BIC-driven K selection
# =============================================================================

using Base.Threads: @threads, nthreads, threadid

# =============================================================================
# Result
# =============================================================================

struct FitResult
    pips::Matrix{Float64}                  # n_genes × K
    gene_offsets::Vector{Float64}          # n_genes (shared across components)
    gene_params::Vector{Matrix{Float64}}   # K-vector; each nf × 3 [emax, log_ec50, log_hill]
    hypers::Vector{Vector{Float64}}        # K-vector; each [μ_ec50, σ_ec50, μ_hill, σ_hill, μ_emax, σ_emax]
    offset_prior::Tuple{Float64,Float64}   # (μ_offset, σ_offset) from MOM
    pi_estimates::Vector{Float64}          # K-vector
    n_components::Int
    dispersions::Vector{Float64}           # phi (not α)
    size_factors_active::Vector{Float64}
    base_means::Vector{Float64}
    gene_mask::BitVector
    gene_names::Vector{String}
    null_lls::Vector{Float64}
    sig_lls::Vector{Float64}               # full-model data LL per gene
    target_ec50::Float64                   # log2 scale
    target_hill::Float64                   # log scale
    bic::Float64
end

function Base.show(io::IO, r::FitResult)
    n_pass = sum(r.gene_mask)
    total_pip = vec(1.0 .- prod(1.0 .- r.pips, dims=2))
    n_sig = count(>(0.5), total_pip)
    @printf(io, "FitResult (%d genes, %d components, %d with PIP>0.5, BIC=%.1f)\n",
            n_pass, r.n_components, n_sig, r.bic)
    for k in 1:r.n_components
        h = r.hypers[k]
        @printf(io, "  Component %d: EC50≈%.0f Hill≈%.2f σ_ec50=%.2f π=%.5f\n",
                k, 2^h[1]-1, exp(h[3]), h[2], r.pi_estimates[k])
    end
    @printf(io, "  Offset prior: μ=%.3f σ=%.3f\n", r.offset_prior[1], r.offset_prior[2])
    @printf(io, "  Target anchor: EC50=%.0f, Hill=%.2f\n", 2^r.target_ec50-1, exp(r.target_hill))
end

# =============================================================================
# Helpers
# =============================================================================

function _compute_sf(K)
    n_s, n_g = size(K)
    lc = log.(K .+ 1.0)
    gm_per_gene = exp.(vec(sum(lc, dims=1) ./ n_s))
    r = (K .+ 1.0) ./ gm_per_gene'
    s = vec(mapslices(row -> (sr = sort(row); sr[(length(sr)+1)÷2]), r, dims=2))
    s ./= exp(sum(log, s) / n_s)
    s
end

function _get_column(data, name::Symbol)
    data isa NamedTuple ? getfield(data, name) :
    data isa AbstractDict ? data[name] :
    error("design must be NamedTuple or Dict")
end

# =============================================================================
# fit()
# =============================================================================

function fit(model::DoseResponseModel, counts::Matrix{<:Real}, design;
             gene_names::Union{Nothing, AbstractVector{<:AbstractString}}=nothing,
             dispersions::Union{Nothing, Vector{Float64}}=nothing,
             n_em::Int=10, min_count::Float64=10.0,
             σ_anchor::Float64=1.0, pi_prior::Float64=15.0,
             κ_σ::Float64=5.0)

    ng_total = size(counts, 2)
    K_all = Float64.(counts)
    dose_raw = _get_column(design, model.dose.column)

    # =========================================================================
    # Phase 0: Preprocessing — use ALL samples, build construct masks
    # =========================================================================
    ns = size(K_all, 1)
    doses_all = Float64.(dose_raw)
    log_doses = model.dose.transform.(doses_all)
    sf = _compute_sf(K_all)

    # Find construct column and build masks
    construct_col = nothing
    charm_mask = trues(ns)  # CHARM: active construct only
    if !isnothing(model.reference)
        for (k, v) in (design isa NamedTuple ? pairs(design) : design)
            any(String(model.reference) .== string.(v)) && (construct_col = k; break)
        end
        isnothing(construct_col) && error("Reference $(model.reference) not found in design columns")
        col_vals = string.(_get_column(design, construct_col))
        ref_str = String(model.reference)
        charm_mask = col_vals .!= ref_str  # CHARM active only in non-reference
        println("Samples: $(ns) total, $(sum(charm_mask)) active (CHARM), $(sum(.!charm_mask)) reference")
    else
        println("No reference construct. $ns samples.")
    end

    # Dispersions
    if isnothing(dispersions)
        baseMeans = Float64[sum(K_all[i, j] / sf[i] for i in 1:ns) / ns for j in 1:ng_total]
        α = Float64[4.0 / max(baseMeans[j], 1) + 0.1 for j in 1:ng_total]
    else
        α = dispersions
        baseMeans = Float64[sum(K_all[i, j] / sf[i] for i in 1:ns) / ns for j in 1:ng_total]
    end
    phis = 1.0 ./ α

    # Filter on control-dose counts (all constructs at lowest dose)
    ctrl = doses_all .== minimum(doses_all)
    ctrl_mean = Float64[sum(K_all[i, j] for i in findall(ctrl)) / sum(ctrl) for j in 1:ng_total]
    gene_mask = ctrl_mean .>= min_count
    !isnothing(dispersions) && (gene_mask .&= (dispersions .> 0))
    fi = findall(gene_mask); nf = length(fi)
    gnames = isnothing(gene_names) ? ["gene_$j" for j in 1:ng_total] : gene_names
    gnf = gnames[fi]
    println("Filtered: $nf / $ng_total genes")

    cf = K_all[:, fi]'  # nf × ns (all samples)
    phf = clamp.(phis[fi], 0.01, 1000.0)

    # log_base: log(baseMean) for each gene (constant across samples)
    log_base = zeros(nf, ns)
    for j in 1:nf, i in 1:ns
        log_base[j, i] = log(max(baseMeans[fi[j]], 0.1))
    end

    # =========================================================================
    # Target-anchored EC50/Hill from ratio crossing (active construct only)
    # =========================================================================
    target_ec50 = _median(log_doses)
    target_loghill = 0.0

    if !isempty(model.targets)
        mech_name, target_gene_sym = first(model.targets)
        target_gene = String(target_gene_sym)
        tidx = findfirst(==(target_gene), gnf)
        if !isnothing(tidx)
            println("\n--- Target gene: $target_gene (anchors $mech_name) ---")
            # Compute ratios using active-construct samples vs reference-construct samples
            unique_d = sort(unique(doses_all))
            ratios = Float64[]; ld_u = Float64[]
            for moi in unique_d
                act_at_d = findall(i -> doses_all[i] == moi && charm_mask[i], 1:ns)
                ref_at_d = findall(i -> doses_all[i] == moi && !charm_mask[i], 1:ns)
                isempty(act_at_d) && continue
                mean_a = sum(cf[tidx, act_at_d] ./ sf[act_at_d]) / length(act_at_d)
                mean_r = isempty(ref_at_d) ? mean_a :
                         sum(cf[tidx, ref_at_d] ./ sf[ref_at_d]) / length(ref_at_d)
                push!(ratios, mean_a / max(mean_r, 0.1))
                push!(ld_u, model.dose.transform(moi))
            end
            bsl = ratios[1]; minr = minimum(ratios)
            half = bsl - 0.5 * (bsl - minr)
            for i in 1:length(ratios)-1
                if ratios[i] >= half && ratios[i+1] <= half
                    frac = (half - ratios[i]) / (ratios[i+1] - ratios[i])
                    target_ec50 = ld_u[i] + frac * (ld_u[i+1] - ld_u[i])
                    break
                end
            end
            @printf("  Ratios: %s\n", join([@sprintf("%.2f", r) for r in ratios], ", "))
            @printf("  EC50 = %.0f MOI (log2 = %.2f), Hill = 1.0\n", 2^target_ec50-1, target_ec50)
        else
            println("Warning: target gene $target_gene not found, using defaults")
        end
    end

    # =========================================================================
    # Phase 1: Null fit (MOM, closed-form)
    # =========================================================================
    println("\nComputing null LLs (MOM)...")
    offsets = zeros(nf)
    null_lls = zeros(nf)
    for j in 1:nf
        gene_mean = sum(cf[j, i] / sf[i] for i in 1:ns) / ns
        ref_mean = exp(sum(log_base[j, :]) / ns)
        offsets[j] = log(max(gene_mean, 0.1) / max(ref_mean, 0.1))
        ll = 0.0
        for i in 1:ns
            mu = max(exp(log_base[j, i] + offsets[j]) * sf[i], 0.01)
            ll += _nb_logpmf_causal(cf[j, i], mu, phf[j])
        end
        null_lls[j] = ll
    end

    μ_off = _median(offsets)
    σ_off = max(_mad(offsets) * 1.4826, 0.1)
    @printf("  Offset prior: μ=%.3f σ=%.3f\n", μ_off, σ_off)

    # =========================================================================
    # Phase 2: Two-component model — CHARM (sparse) + AAV (dense)
    # =========================================================================
    sorted_ld = sort(unique(log_doses))
    dose_range = sorted_ld[end] - sorted_ld[1]
    σ_ec50_prior = dose_range / 4
    σ_hill_prior = 0.5
    σ_emax_prior = 1.5
    bic_penalty = 1.5 * log(ns)

    K = 2
    # Component 1: CHARM — active only in non-reference construct, sparse π, target-anchored
    # Component 2: AAV — active in ALL samples, updatable π
    comp_hypers = [
        Float64[target_ec50, σ_ec50_prior, target_loghill, σ_hill_prior],  # CHARM
        Float64[_median(log_doses), σ_ec50_prior, 0.0, σ_hill_prior],     # AAV (seed at median dose)
    ]
    comp_pi = [pi_prior / nf, 0.5]  # CHARM sparse, AAV starts dense
    comp_params = [zeros(nf, 3), zeros(nf, 3)]
    comp_params[1][:, 2] .= target_ec50   # CHARM ec50
    comp_params[1][:, 3] .= target_loghill
    comp_params[2][:, 2] .= _median(log_doses)  # AAV ec50
    comp_params[2][:, 3] .= 0.0
    active_masks = [charm_mask, trues(ns)]  # CHARM: active only; AAV: all

    n_threads = max(Threads.nthreads(:default) + 1, nthreads() + 1)
    n_pars = 1 + 3*K
    sig_ws = [LBFGSWorkspace(n_pars) for _ in 1:n_threads]
    pips = zeros(nf, K)
    sig_lls = zeros(nf)

    println("\n--- Fitting K=$K (CHARM + AAV), $n_em EM iterations, $nf genes ---")
    @printf("  CHARM: EC50≈%.0f active=%d samples, π=%.5f\n",
            2^target_ec50-1, sum(charm_mask), comp_pi[1])
    @printf("  AAV:   EC50≈%.0f active=%d samples, π=%.5f\n",
            2^_median(log_doses)-1, ns, comp_pi[2])

    for em in 1:n_em
        hypers_mat = vcat([h' for h in comp_hypers]...)

        # E-step
        Threads.@threads for j in 1:nf
            ws = sig_ws[threadid()]
            x = zeros(n_pars)
            x[1] = offsets[j]
            for k in 1:K
                idx = 1 + (k-1)*3
                x[idx+1] = comp_params[k][j, 1]
                x[idx+2] = comp_params[k][j, 2]
                x[idx+3] = comp_params[k][j, 3]
            end

            fg! = (g, p) -> gene_neglogpost_direct_fg!(
                g, p, view(cf, j, :), view(log_base, j, :),
                log_doses, sf, phf[j], hypers_mat, active_masks, μ_off, σ_off, σ_emax_prior)

            lbfgs!(fg!, x, ws; maxiter=50)

            if any(!isfinite, x)
                x[1] = μ_off
                for k in 1:K
                    idx = 1 + (k-1)*3
                    x[idx+1] = 0.0
                    x[idx+2] = comp_hypers[k][1]
                    x[idx+3] = comp_hypers[k][3]
                end
            end
            for k in 1:K
                idx = 1 + (k-1)*3
                x[idx+2] = clamp(x[idx+2], comp_hypers[k][1] - 5.0, comp_hypers[k][1] + 5.0)
                x[idx+3] = clamp(x[idx+3], -5.0, 5.0)
            end

            offsets[j] = x[1]
            for k in 1:K
                idx = 1 + (k-1)*3
                comp_params[k][j, 1] = x[idx+1]
                comp_params[k][j, 2] = x[idx+2]
                comp_params[k][j, 3] = x[idx+3]
            end

            ll_full = sigmoid_data_loglik_direct(
                x, view(cf, j, :), view(log_base, j, :),
                log_doses, sf, phf[j], active_masks)
            sig_lls[j] = isfinite(ll_full) ? ll_full : null_lls[j]

            # Per-component PIPs
            for k in 1:K
                ll_without = sigmoid_data_loglik_direct(
                    x, view(cf, j, :), view(log_base, j, :),
                    log_doses, sf, phf[j], active_masks; skip_k=k)
                Δll_k = ll_full - ll_without
                log_odds = log(max(comp_pi[k], 1e-10) / max(1 - comp_pi[k], 1e-10)) +
                           Δll_k - bic_penalty
                pips[j, k] = _sigmoid(log_odds)
            end
        end

        # M-step
        for k in 1:K
            n_eff_k = sum(view(pips, :, k))
            w_k = view(pips, :, k) ./ max(n_eff_k, 1e-10)

            # π: CHARM fixed sparse, AAV data-driven
            if k == 1
                comp_pi[k] = pi_prior / nf
            else
                comp_pi[k] = (n_eff_k + 1.0) / (nf + 2.0)
            end

            # EC50 (CHARM anchored, AAV free)
            ec50_vals = comp_params[k][:, 2]
            data_μe = sum(w_k .* ec50_vals)
            if k == 1 && !isempty(model.targets)
                prior_prec = 1.0 / σ_anchor^2
                new_μe = (n_eff_k * data_μe + prior_prec * target_ec50) / (n_eff_k + prior_prec)
            else
                new_μe = data_μe
            end
            data_σe² = sum(w_k .* (ec50_vals .- new_μe).^2)
            new_σe = clamp(sqrt((n_eff_k * data_σe² + κ_σ * σ_ec50_prior^2) / (n_eff_k + κ_σ)), 0.2, 2.0)

            # Hill (CHARM anchored, AAV free)
            hill_vals = comp_params[k][:, 3]
            data_μh = sum(w_k .* hill_vals)
            if k == 1 && !isempty(model.targets)
                prior_prec = 1.0 / σ_anchor^2
                new_μh = (n_eff_k * data_μh + prior_prec * target_loghill) / (n_eff_k + prior_prec)
            else
                new_μh = data_μh
            end
            data_σh² = sum(w_k .* (hill_vals .- new_μh).^2)
            new_σh = clamp(sqrt((n_eff_k * data_σh² + κ_σ * σ_hill_prior^2) / (n_eff_k + κ_σ)), 0.1, 1.5)

            comp_hypers[k] = [new_μe, new_σe, new_μh, new_σh]
        end

        # Diagnostic
        for k in 1:K
            h = comp_hypers[k]
            n_eff_k = sum(view(pips, :, k))
            label = k == 1 ? "CHARM" : "AAV"
            @printf("  EM %d %s: π=%.5f EC50≈%.0f Hill≈%.2f σe=%.2f PIP>0.5=%d (n_eff=%.1f)\n",
                    em, label, comp_pi[k], 2^h[1]-1, exp(h[3]), h[2],
                    count(>(0.5), view(pips, :, k)), n_eff_k)
        end
    end

    # BIC
    total_ll = sum(sig_lls)
    n_hyper_params = K * 4 + 2
    bic = -2 * total_ll + n_hyper_params * log(nf)

    FitResult(pips, offsets, comp_params, comp_hypers,
              (μ_off, σ_off), comp_pi, K,
              phf, sf, baseMeans[fi],
              gene_mask, gnf, null_lls, sig_lls,
              target_ec50, target_loghill, bic)
end
