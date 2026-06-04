# =============================================================================
# Hand-rolled L-BFGS with backtracking line search.
# Zero dependencies. Thread-safe with pre-allocated workspace.
# =============================================================================

"""
    LBFGSWorkspace(n, m=5)

Pre-allocated buffers for L-BFGS on n-dimensional problems with m correction pairs.
Create one per thread and reuse across genes.
"""
struct LBFGSWorkspace
    S::Vector{Vector{Float64}}   # correction vectors s_k = x_{k+1} - x_k
    Y::Vector{Vector{Float64}}   # correction vectors y_k = g_{k+1} - g_k
    ρ::Vector{Float64}           # 1 / (s_k' y_k)
    α_buf::Vector{Float64}       # scratch for two-loop recursion
    q::Vector{Float64}           # search direction scratch
    g::Vector{Float64}           # gradient
    g_new::Vector{Float64}       # gradient at trial point
    x_new::Vector{Float64}       # trial point
    d::Vector{Float64}           # search direction
end

function LBFGSWorkspace(n::Int, m::Int=5)
    LBFGSWorkspace(
        [zeros(n) for _ in 1:m],
        [zeros(n) for _ in 1:m],
        zeros(m),
        zeros(m),
        zeros(n),
        zeros(n),
        zeros(n),
        zeros(n),
        zeros(n),
    )
end

"""
    lbfgs!(fg!, x, ws; m=5, maxiter=50, gtol=1e-4)

Minimize f(x) using L-BFGS. Mutates `x` in-place with the minimizer.

Arguments:
- `fg!(g, x) -> f`: compute objective f and gradient g at x
- `x`: initial point (mutated to minimizer)
- `ws`: pre-allocated LBFGSWorkspace
- `m`: number of correction pairs (default 5)
- `maxiter`: maximum iterations
- `gtol`: convergence tolerance on gradient infinity norm

Returns `(f_min, n_iters)`.
"""
function lbfgs!(fg!, x::Vector{Float64}, ws::LBFGSWorkspace;
                m::Int=5, maxiter::Int=50, gtol::Float64=1e-4)
    n = length(x)
    S = ws.S
    Y = ws.Y
    ρ = ws.ρ
    α_buf = ws.α_buf
    q = ws.q
    g = ws.g
    g_new = ws.g_new
    x_new = ws.x_new
    d = ws.d

    f = fg!(g, x)
    k = 0

    for iter in 1:maxiter
        # Check convergence
        gmax = 0.0
        @inbounds for i in 1:n
            a = abs(g[i])
            a > gmax && (gmax = a)
        end
        gmax < gtol && return (f, iter)

        # === Two-loop recursion: compute search direction ===
        @inbounds for i in 1:n
            q[i] = g[i]
        end

        bound = min(k, m)

        # First loop (backward)
        @inbounds for i in bound:-1:1
            idx = mod1(k - bound + i, m)
            dot_sq = 0.0
            for j in 1:n
                dot_sq += S[idx][j] * q[j]
            end
            α_buf[i] = ρ[idx] * dot_sq
            for j in 1:n
                q[j] -= α_buf[i] * Y[idx][j]
            end
        end

        # Initial Hessian scaling: γ = s'y / y'y
        if k > 0
            idx = mod1(k, m)
            sy = 0.0
            yy = 0.0
            @inbounds for j in 1:n
                sy += S[idx][j] * Y[idx][j]
                yy += Y[idx][j] * Y[idx][j]
            end
            γ = sy / max(yy, 1e-30)
            @inbounds for j in 1:n
                q[j] *= γ
            end
        end

        # Second loop (forward)
        @inbounds for i in 1:bound
            idx = mod1(k - bound + i, m)
            dot_yq = 0.0
            @inbounds for j in 1:n
                dot_yq += Y[idx][j] * q[j]
            end
            β = ρ[idx] * dot_yq
            @inbounds for j in 1:n
                q[j] += (α_buf[i] - β) * S[idx][j]
            end
        end

        # Search direction: d = -q
        dg = 0.0
        @inbounds for j in 1:n
            d[j] = -q[j]
            dg += g[j] * d[j]
        end

        # Not a descent direction — reset
        if dg >= 0.0
            @inbounds for j in 1:n
                d[j] = -g[j]
            end
            dg = 0.0
            @inbounds for j in 1:n
                dg += g[j] * d[j]
            end
            k = 0  # reset history
        end

        # === Backtracking line search (Armijo condition) ===
        α_step = 1.0
        @inbounds for j in 1:n
            x_new[j] = x[j] + α_step * d[j]
        end
        f_new = fg!(g_new, x_new)

        for _ls in 1:20
            f_new <= f + 1e-4 * α_step * dg && break
            α_step *= 0.5
            @inbounds for j in 1:n
                x_new[j] = x[j] + α_step * d[j]
            end
            f_new = fg!(g_new, x_new)
        end

        # === Store correction pair ===
        idx = mod1(k + 1, m)
        sy = 0.0
        @inbounds for j in 1:n
            S[idx][j] = x_new[j] - x[j]
            Y[idx][j] = g_new[j] - g[j]
            sy += S[idx][j] * Y[idx][j]
        end
        ρ[idx] = sy > 1e-30 ? 1.0 / sy : 0.0

        # Update state
        @inbounds for j in 1:n
            x[j] = x_new[j]
            g[j] = g_new[j]
        end
        f = f_new
        k += 1
    end

    return (f, maxiter)
end
