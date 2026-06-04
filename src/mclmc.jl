# =============================================================================
# Microcanonical Langevin Monte Carlo (MCLMC)
#
# Ported from BlackJAX (Robnik & Seljak, 2023).
# Uses ESH dynamics with McLachlan integrator + partial momentum refresh.
# Zero external dependencies beyond ForwardDiff (already in module).
# =============================================================================

# McLachlan palindromic integrator coefficients [b1, a1, b2, a1, b1]
const _MCL_B1 = 0.1931833275037836
const _MCL_A1 = 0.5
const _MCL_B2 = 1.0 - 2.0 * _MCL_B1

# =============================================================================
# ESH momentum update (one sub-step)
#
# Updates unit momentum via the ESH (Ensemble of Spheres Hamiltonian)
# dynamics. Avoids exponential overflow by algebraic rearrangement.
#
# u_out:   output unit momentum
# kg:      output kinetic gradient (velocity for position update)
# u:       input unit momentum
# neggrad: gradient of NEGATIVE log-density (= ∇neglogpost)
# ε, coef: step size and integrator coefficient
# prev_ke: accumulated kinetic energy change from prior sub-steps
# sqrtM:   sqrt of diagonal inverse mass matrix
# =============================================================================

function _esh_step!(u_out, kg, u, neggrad, ε, coef, prev_ke, sqrtM)
    d = length(u)

    # Preconditioned log-density gradient: g = -neggrad * sqrtM
    g_norm_sq = 0.0
    @inbounds for i in 1:d
        v = -neggrad[i] * sqrtM[i]
        kg[i] = v
        g_norm_sq += v * v
    end
    g_norm = sqrt(g_norm_sq)

    if g_norm < 1e-30
        copyto!(u_out, u)
        @inbounds for i in 1:d; kg[i] = u[i] * sqrtM[i]; end
        return prev_ke
    end

    # Normalized gradient and projection
    inv_gn = 1.0 / g_norm
    proj = 0.0
    @inbounds for i in 1:d
        kg[i] *= inv_gn           # kg = ĝ (unit gradient direction)
        proj += u[i] * kg[i]
    end

    δ = ε * coef * g_norm / (d - 1)
    ζ = exp(-δ)

    # ESH update (no exponentials of large arguments)
    a = (1.0 - ζ) * (1.0 + ζ + proj * (1.0 - ζ))
    b = 2.0 * ζ
    norm_sq = 0.0
    @inbounds for i in 1:d
        u_out[i] = a * kg[i] + b * u[i]
        norm_sq += u_out[i] * u_out[i]
    end
    inv_n = 1.0 / sqrt(norm_sq)
    @inbounds for i in 1:d
        u_out[i] *= inv_n
        kg[i] = u_out[i] * sqrtM[i]   # kinetic gradient for position update
    end

    ke = (δ - log(2.0) + log(max(1.0 + proj + (1.0 - proj) * ζ * ζ, 1e-30))) * (d - 1) + prev_ke
    return ke
end

# =============================================================================
# Partial momentum refresh (Ornstein-Uhlenbeck on the sphere)
# =============================================================================

function _refresh!(u, half_ε, L, rng)
    isinf(L) && return
    d = length(u)
    ν = sqrt((exp(2.0 * half_ε / L) - 1.0) / d)
    norm_sq = 0.0
    @inbounds for i in 1:d
        u[i] += ν * randn(rng)
        norm_sq += u[i] * u[i]
    end
    inv_n = 1.0 / sqrt(norm_sq)
    @inbounds for i in 1:d
        u[i] *= inv_n
    end
end

# =============================================================================
# Main sampler
# =============================================================================

"""
    mclmc_sample(neglogpost, x0; kwargs...) -> (samples, logps, best_x, best_logp)

Run MCLMC on `neglogpost(x) → Float64` (negative log-posterior).

Uses ForwardDiff for gradients. Adapts step size during warmup by targeting
a specified energy variance.

Returns
- `samples::Matrix{Float64}` — `n_samples × d`
- `logps::Vector{Float64}` — log-posterior at each sample
- `best_x::Vector{Float64}` — MAP estimate (highest log-posterior found)
- `best_logp::Float64` — log-posterior at MAP
"""
function mclmc_sample(neglogpost::Function, x0::Vector{Float64};
                      n_warmup::Int=500, n_samples::Int=500,
                      rng::AbstractRNG=MersenneTwister(abs(rand(Int))),
                      inv_mass_diag::Union{Nothing, Vector{Float64}}=nothing)
    d = length(x0)
    d < 2 && error("MCLMC requires d ≥ 2")

    sqrtM = isnothing(inv_mass_diag) ? ones(d) : sqrt.(inv_mass_diag)

    # ── State ──
    x = copy(x0)
    u = randn(rng, d)
    u_norm = sqrt(dot(u, u)); u ./= u_norm
    neggrad = similar(x)
    cfg = ForwardDiff.GradientConfig(neglogpost, x)
    ForwardDiff.gradient!(neggrad, neglogpost, x, cfg)
    logp = -neglogpost(x)

    # ── Buffers ──
    u2     = similar(u)
    kg     = similar(u)
    x_prev = similar(x)
    ng_prev = similar(neggrad)

    # ── Tuning parameters ──
    ε   = 0.4 * sqrt(Float64(d))
    L   = sqrt(Float64(d)) * ε
    target_evar = 5e-4 * d
    ΔE_buf = Float64[]
    adapt_every = max(50, n_warmup ÷ 10)

    # ── Output ──
    samples  = zeros(n_samples, d)
    logps    = zeros(n_samples)
    best_x   = copy(x)
    best_logp = logp

    n_total = n_warmup + n_samples

    for t in 1:n_total
        old_logp = logp
        copyto!(x_prev, x)
        copyto!(ng_prev, neggrad)

        # ── Half momentum refresh ──
        _refresh!(u, ε * 0.5, L, rng)

        # ── McLachlan integrator: b1, a1, b2, a1, b1 ──

        # Momentum (b1)
        ke = _esh_step!(u2, kg, u, neggrad, ε, _MCL_B1, 0.0, sqrtM)
        copyto!(u, u2)

        # Position (a1)
        @inbounds for i in 1:d; x[i] += ε * _MCL_A1 * kg[i]; end
        ForwardDiff.gradient!(neggrad, neglogpost, x, cfg)

        # Momentum (b2)
        ke = _esh_step!(u2, kg, u, neggrad, ε, _MCL_B2, ke, sqrtM)
        copyto!(u, u2)

        # Position (a1)
        @inbounds for i in 1:d; x[i] += ε * _MCL_A1 * kg[i]; end
        ForwardDiff.gradient!(neggrad, neglogpost, x, cfg)

        # Momentum (b1) — final, no kinetic grad needed
        ke = _esh_step!(u2, kg, u, neggrad, ε, _MCL_B1, ke, sqrtM)
        copyto!(u, u2)

        logp = -neglogpost(x)

        # ── Half momentum refresh ──
        _refresh!(u, ε * 0.5, L, rng)

        # ── NaN / Inf guard ──
        ok = isfinite(logp)
        @inbounds for i in 1:d
            ok &= isfinite(x[i]) & isfinite(neggrad[i])
        end
        if !ok
            copyto!(x, x_prev)
            copyto!(neggrad, ng_prev)
            logp = old_logp
            u .= randn(rng, d)
            u_norm = sqrt(dot(u, u)); u ./= u_norm
            continue
        end

        ΔE = ke - logp + old_logp

        # ── Track MAP ──
        if logp > best_logp
            best_logp = logp
            copyto!(best_x, x)
        end

        # ── Warmup: adapt step size ──
        if t <= n_warmup
            push!(ΔE_buf, ΔE)
            if t % adapt_every == 0 && length(ΔE_buf) >= 10
                n = length(ΔE_buf)
                m = sum(ΔE_buf) / n
                v = sum((e - m)^2 for e in ΔE_buf) / max(n - 1, 1)
                if v > 0 && isfinite(v)
                    ε *= clamp(sqrt(target_evar / v), 0.5, 2.0)
                    L  = sqrt(Float64(d)) * ε
                end
                empty!(ΔE_buf)
            end
        else
            idx = t - n_warmup
            @inbounds for i in 1:d; samples[idx, i] = x[i]; end
            logps[idx] = logp
        end
    end

    return samples, logps, best_x, best_logp
end
