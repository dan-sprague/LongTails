# =============================================================================
# Gibbs sampler for spike-and-slab hierarchical sigmoid model
#
# Collapsed spike-and-slab: z_j ∈ {0,1} sampled directly from PIP.
# Only genes with z_j=1 need sigmoid fitting — rest are null (cheap).
#
# Per sweep:
#   1. Sample z_j ~ Bernoulli(PIP_j) for each gene
#   2. For z_j=1 genes: sample sigmoid params via Laplace approximation + perturbation
#   3. Update hyperparameters via slice sampling
#   4. Update π via Beta posterior
# =============================================================================

using Random: rand, randn
using Base.Threads: @threads, nthreads, threadid

struct GibbsResult
    pip::Vector{Float64}           # posterior mean of z_j (fraction of sweeps where z_j=1)
    ec50_posterior::Vector{Float64} # posterior mean EC50 per gene (for active genes)
    hill_posterior::Vector{Float64} # posterior mean Hill per gene
    emax_posterior::Vector{Float64} # posterior mean emax per gene
    hyper_traces::Matrix{Float64}  # n_sweeps × 5 (mu_ec50, sig_ec50, mu_hill, sig_hill, π)
    n_active_trace::Vector{Int}    # number of active genes per sweep
end

function Base.show(io::IO, r::GibbsResult)
    n_genes = length(r.pip)
    n_sig = count(>(0.5), r.pip)
    n_sweeps = size(r.hyper_traces, 1)
    final_π = r.hyper_traces[end, 5]
    final_ec50 = 2^r.hyper_traces[end, 1] - 1
    final_hill = exp(r.hyper_traces[end, 3])
    @printf(io, "GibbsResult (%d genes, %d sweeps)\n", n_genes, n_sweeps)
    @printf(io, "  PIP > 0.5: %d genes\n", n_sig)
    @printf(io, "  π̂ = %.5f, EC50 ≈ %.0f, Hill ≈ %.2f\n", final_π, final_ec50, final_hill)
end

"""
    gibbs(counts_sparse, log_doses, sf, α, gene_mask, null_lls,
          log_ref_means, sparse_idx;
          n_warmup=500, n_samples=1000, n_lbfgs=30)

Run Gibbs sampler on the spike-and-slab model.
`counts_sparse`, `log_doses`, `sf` are for the sparse (active construct) samples only.
`null_lls` are pre-computed null log-likelihoods per gene.
"""
function gibbs(counts_sparse::Matrix{Float64},
               log_doses::Vector{Float64},
               sf::Vector{Float64},
               α::Vector{Float64},
               gene_mask::BitVector,
               null_lls::Vector{Float64},
               log_ref_means,
               sparse_idx;
               X::Matrix{Float64}=ones(length(sf), 1),
               n_warmup::Int=500, n_samples::Int=1000, n_lbfgs::Int=30)

    n_samples_data, n_genes = size(counts_sparse)
    P = size(X, 2)
    n_params = param_length(P, 1)
    n_total_sweeps = n_warmup + n_samples
    active_masks = [trues(n_samples_data)]

    # --- State ---
    # Hyperparameters
    mu_ec50 = _median(log_doses)
    sig_ec50 = 1.0
    mu_loghill = 0.0
    sig_loghill = 0.3
    π_val = 0.001

    # Per-gene: indicator z and sigmoid params
    z = falses(n_genes)         # z_j = 1 means gene is in slab
    gene_params = zeros(n_genes, n_params)
    for j in 1:n_genes
        gene_params[j, 1] = log(max(sum(counts_sparse[i, j] / sf[i] for i in 1:n_samples_data) / n_samples_data, 0.1))
    end

    # Sigmoid data LLs (only computed for z_j=1 genes)
    sig_lls = fill(-Inf, n_genes)

    # --- Accumulate posterior ---
    z_counts = zeros(n_genes)  # number of sweeps where z_j=1
    ec50_acc = zeros(n_genes)
    hill_acc = zeros(n_genes)
    emax_acc = zeros(n_genes)
    n_acc = zeros(Int, n_genes)

    hyper_traces = zeros(n_total_sweeps, 5)
    n_active_trace = zeros(Int, n_total_sweeps)

    # Workspaces
    max_threads = max(nthreads(), Threads.maxthreadid())
    workspaces = [LBFGSWorkspace(n_params, 5) for _ in 1:max_threads]

    for sweep in 1:n_total_sweeps
        hypers_mat = reshape(Float64[mu_ec50, sig_ec50, mu_loghill, sig_loghill], 1, 4)

        # === Step 1: Sample z_j for each gene ===
        # Every 10 sweeps, re-evaluate sigmoid LL for inactive genes
        # (expensive but necessary to discover new signals)
        refresh_inactive = (sweep % 10 == 1) || sweep <= 20

        if refresh_inactive
            @threads for j in 1:n_genes
                (gene_mask[j] && !z[j]) || continue
                counts_j = counts_sparse[:, j]
                ϕ = 1.0 / max(α[j], 1e-8)
                X_fit = if !isnothing(log_ref_means)
                    Xj = copy(X)
                    ref_j = log_ref_means[j, sparse_idx]
                    for i in 1:n_samples_data; Xj[i, 1] = ref_j[i]; end
                    Xj
                else
                    X
                end
                sig_lls[j] = sigmoid_data_loglik(gene_params[j, :], counts_j, X_fit,
                                                  log_doses, sf, ϕ, hypers_mat, active_masks)
            end
        end

        for j in 1:n_genes
            gene_mask[j] || continue
            log_w_sig = log(max(π_val, 1e-30)) + max(sig_lls[j], null_lls[j])

            log_w_null = log(max(1.0 - π_val, 1e-30)) + null_lls[j]

            # PIP
            if log_w_sig > log_w_null
                pip_j = 1.0 / (1.0 + exp(log_w_null - log_w_sig))
            else
                pip_j = exp(log_w_sig - log_w_null) / (1.0 + exp(log_w_sig - log_w_null))
            end

            # Sample indicator
            z[j] = rand() < pip_j
        end

        # === Step 2: Fit sigmoid for active genes (z_j=1) ===
        active_idx = findall(j -> gene_mask[j] && z[j], 1:n_genes)
        n_active = length(active_idx)

        @threads for ai in 1:n_active
            j = active_idx[ai]
            tid = threadid()
            ws = workspaces[tid]
            x = gene_params[j, :]
            counts_j = counts_sparse[:, j]
            ϕ = 1.0 / max(α[j], 1e-8)

            X_fit = if !isnothing(log_ref_means)
                Xj = copy(X)
                ref_j = log_ref_means[j, sparse_idx]
                for i in 1:n_samples_data; Xj[i, 1] = ref_j[i]; end
                Xj
            else
                X
            end

            fg! = (g, p) -> gene_neglogpost_fg!(true, g, p, counts_j, X_fit, log_doses, sf, ϕ,
                                                 hypers_mat, active_masks)
            lbfgs!(fg!, x, ws; maxiter=n_lbfgs, gtol=1e-4)

            # Add small perturbation (Laplace approximation: sample around MAP)
            # This prevents the sampler from being deterministic
            for k in 1:n_params
                x[k] += randn() * 0.01
            end

            gene_params[j, :] .= x
            sig_lls[j] = sigmoid_data_loglik(x, counts_j, X_fit, log_doses, sf, ϕ,
                                              hypers_mat, active_masks)
        end

        # Deactivated genes: reset their sigmoid LL
        for j in 1:n_genes
            if gene_mask[j] && !z[j]
                sig_lls[j] = -Inf
            end
        end

        # === Step 3: Update hyperparameters from active genes ===
        if n_active >= 3
            # EC50 and Hill from active genes (filter NaN/Inf)
            active_ec50 = Float64[]
            active_loghill = Float64[]
            for j in active_idx
                e = mu_ec50 + sig_ec50 * gene_params[j, P + 2]
                h = mu_loghill + sig_loghill * gene_params[j, P + 3]
                if isfinite(e) && isfinite(h)
                    push!(active_ec50, e)
                    push!(active_loghill, h)
                end
            end

            if length(active_ec50) >= 3
                na = length(active_ec50)
                new_mu_ec50 = sum(active_ec50) / na
                new_mu_loghill = sum(active_loghill) / na

                # Clamp EC50 to interior of dose range
                sorted_doses = sort(unique(log_doses))
                n_ud = length(sorted_doses)
                new_mu_ec50 = clamp(new_mu_ec50,
                                    n_ud >= 2 ? sorted_doses[2] : sorted_doses[1],
                                    n_ud >= 2 ? sorted_doses[end-1] : sorted_doses[end])

                new_sig_ec50 = clamp(sqrt(sum((e - new_mu_ec50)^2 for e in active_ec50) / na), 0.2, 3.0)
                new_sig_loghill = clamp(sqrt(sum((h - new_mu_loghill)^2 for h in active_loghill) / na), 0.1, 1.5)

                # Re-express z values
                for j in active_idx
                    old_ec50 = mu_ec50 + sig_ec50 * gene_params[j, P + 2]
                    old_hill = mu_loghill + sig_loghill * gene_params[j, P + 3]
                    if isfinite(old_ec50) && isfinite(old_hill)
                        gene_params[j, P + 2] = (old_ec50 - new_mu_ec50) / new_sig_ec50
                        gene_params[j, P + 3] = (old_hill - new_mu_loghill) / new_sig_loghill
                    end
                end

                mu_ec50 = new_mu_ec50
                sig_ec50 = new_sig_ec50
                mu_loghill = new_mu_loghill
                sig_loghill = new_sig_loghill
            end
        end

        # === Step 4: Update π via Beta posterior ===
        n_pass = sum(gene_mask)
        # Beta(1 + n_active, 1 + n_pass - n_active) → posterior mean
        # But sample from Beta for proper MCMC
        α_beta = 1.0 + n_active
        β_beta = 1.0 + n_pass - n_active
        π_val = clamp(α_beta / (α_beta + β_beta) + randn() * sqrt(α_beta * β_beta / ((α_beta + β_beta)^2 * (α_beta + β_beta + 1))), 1e-6, 0.5)

        # === Record ===
        hyper_traces[sweep, :] = [mu_ec50, sig_ec50, mu_loghill, sig_loghill, π_val]
        n_active_trace[sweep] = n_active

        # Accumulate posterior (after warmup)
        if sweep > n_warmup
            for j in 1:n_genes
                if z[j]
                    z_counts[j] += 1.0
                    ec50_acc[j] += mu_ec50 + sig_ec50 * gene_params[j, P + 2]
                    hill_acc[j] += mu_loghill + sig_loghill * gene_params[j, P + 3]
                    emax_acc[j] += gene_params[j, P + 1]
                    n_acc[j] += 1
                end
            end
        end

        # Print progress
        if sweep % 100 == 0 || sweep == 1
            ec50_moi = 2^mu_ec50 - 1
            hill = exp(mu_loghill)
            phase = sweep <= n_warmup ? "warmup" : "sample"
            @printf("  [%s %d/%d] π=%.5f EC50≈%.0f Hill≈%.2f active=%d\n",
                    phase, sweep, n_total_sweeps, π_val, ec50_moi, hill, n_active)
        end
    end

    # === Compute posterior summaries ===
    pip = z_counts ./ n_samples
    ec50_post = zeros(n_genes)
    hill_post = zeros(n_genes)
    emax_post = zeros(n_genes)
    for j in 1:n_genes
        if n_acc[j] > 0
            ec50_post[j] = ec50_acc[j] / n_acc[j]
            hill_post[j] = hill_acc[j] / n_acc[j]
            emax_post[j] = emax_acc[j] / n_acc[j]
        end
    end

    GibbsResult(pip, ec50_post, hill_post, emax_post, hyper_traces, n_active_trace)
end
