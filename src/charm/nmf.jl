# =============================================================================
# Non-negative Matrix Factorization (multiplicative updates)
# =============================================================================

"""
    run_nmf(X, K=2; n_iter=500, seed=42)

NMF via multiplicative updates on non-negative matrix X (genes × doses).
Returns (W, H) where X ≈ W * H.
W: genes × K (per-gene factor weights)
H: K × doses (factor dose profiles, rows normalized to max=1)
"""
function run_nmf(X::Matrix{Float64}, K::Int=2; n_iter::Int=500, seed::Int=42)
    rng = MersenneTwister(seed)
    n_g, n_d = size(X)

    W = abs.(randn(rng, n_g, K))
    H = abs.(randn(rng, K, n_d))

    for _ in 1:n_iter
        # Update H
        @inbounds for k in 1:K, d in 1:n_d
            num = 0.0; den = 0.0
            for g in 1:n_g
                wh = 0.0
                for kk in 1:K; wh += W[g, kk] * H[kk, d]; end
                num += W[g, k] * X[g, d]
                den += W[g, k] * wh
            end
            H[k, d] *= num / max(den, 1e-10)
        end

        # Update W
        @inbounds for g in 1:n_g, k in 1:K
            num = 0.0; den = 0.0
            for d in 1:n_d
                wh = 0.0
                for kk in 1:K; wh += W[g, kk] * H[kk, d]; end
                num += X[g, d] * H[k, d]
                den += wh * H[k, d]
            end
            W[g, k] *= num / max(den, 1e-10)
        end
    end

    # Normalize: scale each H row to max=1, absorb scale into W
    for k in 1:K
        s = maximum(H[k, :])
        if s > 0
            H[k, :] ./= s
            W[:, k] .*= s
        end
    end

    return W, H
end

"""
    learn_tox_shapes(data::CharmData; K=2, min_lfc=0.5, n_iter=500)

Learn toxicity dose-response shapes from reference construct via NMF.
1. Identify dose-responsive genes in reference (|LFC| > min_lfc at max dose)
2. Build |log2 FC| matrix
3. NMF → factor dose profiles

Returns NMFResult with factors ordered by peak dose (latest-peaking first).
"""
function learn_tox_shapes(data::CharmData; K::Int=2, min_lfc::Float64=0.5, n_iter::Int=500)
    dm_ref = dose_level_means(data.K_ref, data.sf_ref, data.dose_groups_ref)
    n_doses = length(data.unique_doses)

    # Identify dose-responsive genes in reference
    sig_indices = Int[]
    sig_names = String[]
    for (idx, gi) in enumerate(data.fi)
        baseline = max(dm_ref[idx, 1], 0.5)
        high = max(dm_ref[idx, end], 0.5)
        lfc = abs(log2(high / baseline))
        if baseline >= 5.0 && lfc > min_lfc
            push!(sig_indices, idx)
            push!(sig_names, data.gene_names[gi])
        end
    end

    length(sig_indices) < K && error("Too few dose-responsive genes in reference ($(length(sig_indices)))")

    # Build |log2 FC| matrix for NMF
    fc = fold_change_matrix(dm_ref[sig_indices, :])

    W, H = run_nmf(fc, K; n_iter=n_iter)

    # Order factors by peak dose (latest-peaking first = most likely tox)
    peak_dose = [argmax(H[k, :]) for k in 1:K]
    order = sortperm(peak_dose, rev=true)
    W = W[:, order]
    H = H[order, :]

    NMFResult(W, H, sig_indices, sig_names)
end
