# =============================================================================
# Sigmoid fitting for dose-response curves
# =============================================================================

"""
    sigmoid_at(logdose, logec50, hill=1.0)

Evaluate sigmoid function at a log-dose value.
"""
@inline sigmoid_at(logdose, logec50, hill=1.0) = 1.0 / (1.0 + exp(-hill * (logdose - logec50)))

"""
    fit_sigmoid(logdoses, frac; hill=1.0)

Fit a 3PL sigmoid to dose-response data: frac = 1 + emax / (1 + exp(-hill*(logdose - logec50)))
With fixed Hill, fits emax and logec50 via Levenberg-Marquardt with backtracking.
Returns (emax, logec50).
"""
function fit_sigmoid(logdoses::Vector{Float64}, frac::Vector{Float64};
                     hill::Float64=1.0,
                     start_emax::Float64=minimum(frac) - 1.0,
                     start_logec50::Float64=12.0,
                     maxiter::Int=200)
    emax = start_emax
    logec50 = start_logec50
    n = length(logdoses)

    function sse(e, l)
        s = 0.0
        for i in 1:n
            sig = sigmoid_at(logdoses[i], l, hill)
            s += (frac[i] - (1.0 + e * sig))^2
        end
        s
    end

    best_sse = sse(emax, logec50)

    for iter in 1:maxiter
        # Residuals and Jacobian
        r = Vector{Float64}(undef, n)
        J = Matrix{Float64}(undef, n, 2)
        for i in 1:n
            s = sigmoid_at(logdoses[i], logec50, hill)
            r[i] = frac[i] - (1.0 + emax * s)
            J[i, 1] = -s                              # d/d(emax)
            J[i, 2] = emax * hill * s * (1.0 - s)     # d/d(logec50)
        end

        # Levenberg-Marquardt step
        JtJ = J' * J
        JtJ[1,1] += 1e-6; JtJ[2,2] += 1e-6
        delta = JtJ \ (J' * r)

        # Backtracking
        step = 1.0
        for _ in 1:20
            e_new = emax + step * delta[1]
            l_new = clamp(logec50 + step * delta[2], 5.0, 20.0)
            new_sse = sse(e_new, l_new)
            if new_sse < best_sse
                emax = e_new
                logec50 = l_new
                best_sse = new_sse
                break
            end
            step *= 0.5
        end

        maximum(abs.(delta) .* step) < 1e-8 && break
    end

    return emax, logec50
end

"""
    fit_charm_shape(data::CharmData, target_gene_idx::Int)

Fit PRNP-like sigmoid from the target gene's reference-normalized dose-response.
Returns SigmoidFit with Hill=1.
"""
function fit_charm_shape(data::CharmData, target_gene_idx::Int)
    dm_act = dose_level_means(data.K_act, data.sf_act, data.dose_groups_act)
    dm_ref = dose_level_means(data.K_ref, data.sf_ref, data.dose_groups_ref)

    frac = ref_normalized_profile(target_gene_idx, dm_act, dm_ref)

    # Smart start for logec50: dose where frac ≈ midpoint
    mid = (1.0 + minimum(frac)) / 2.0
    mid_idx = argmin(abs.(frac .- mid))
    start_ec50 = data.logdoses[mid_idx]

    emax, logec50 = fit_sigmoid(data.logdoses, frac;
        start_emax = minimum(frac) - 1.0,
        start_logec50 = start_ec50)

    # Evaluate shape at each dose (Hill=1 sigmoid)
    f_shape = [sigmoid_at(data.logdoses[di], logec50) for di in 1:length(data.logdoses)]

    SigmoidFit(logec50, emax, 1.0, f_shape, frac)
end
