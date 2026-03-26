# =============================================================================
# fit(model, counts, design) — target-anchored spike-and-slab
#
# 1. If model.reference: separate ref/active samples, compute ref means
# 2. If model.targets: fit target gene → anchor EC50/Hill from data
# 3. Null: offset + slope (Adam 100 steps), report data LL
# 4. Sigmoid: offset + sigmoid (Adam 200 steps), hierarchical prior
# 5. EM with target-anchored M-step
# =============================================================================

using Base.Threads: @threads, nthreads, threadid

# =============================================================================
# Result
# =============================================================================

struct FitResult
    pips::Vector{Float64}
    gene_params::Matrix{Float64}   # n_genes × 4 (offset, raw_emax, z_ec50, z_hill)
    hypers::Vector{Float64}        # [mu_ec50, sig_ec50, mu_loghill, sig_loghill]
    pi_estimate::Float64
    dispersions::Vector{Float64}
    size_factors_active::Vector{Float64}
    base_means::Vector{Float64}
    gene_mask::BitVector
    gene_names::Vector{String}
    null_lls::Vector{Float64}
    sig_lls::Vector{Float64}
    target_ec50::Float64           # log2 scale
    target_hill::Float64           # log scale
end

function Base.show(io::IO, r::FitResult)
    n_pass = sum(r.gene_mask); n_sig = count(>(0.5), r.pips)
    @printf(io, "FitResult (%d genes, %d with PIP>0.5)\n", n_pass, n_sig)
    @printf(io, "  EC50 ≈ %.0f, Hill ≈ %.2f, π = %.5f\n",
            2^r.hypers[1]-1, exp(r.hypers[3]), r.pi_estimate)
    @printf(io, "  Target anchor: EC50=%.0f, Hill=%.2f\n", 2^r.target_ec50-1, exp(r.target_hill))
end

# =============================================================================
# Core helpers
# =============================================================================

# nb_logpmf from negbin.jl, _sigmoid/_softplus from causal/likelihood.jl

function _adam!(grad_fn, x::Vector{Float64}; n_steps::Int=100, lr::Float64=0.02)
    n = length(x); m = zeros(n); v = zeros(n); g = zeros(n)
    for t in 1:n_steps
        grad_fn(g, x)
        @inbounds for i in 1:n
            m[i] = 0.9*m[i] + 0.1*g[i]; v[i] = 0.999*v[i] + 0.001*g[i]^2
            x[i] -= lr * (m[i]/(1-0.9^t)) / (sqrt(v[i]/(1-0.999^t)) + 1e-8)
        end
    end
end

function _compute_sf(K)
    # K is n_samples × n_genes. Returns n_samples size factors.
    # DESeq2 median-of-ratios: per-gene geometric mean, then per-sample median ratio
    n_s, n_g = size(K)
    lc = log.(K .+ 1.0)
    # Geometric mean per gene (across samples)
    gm_per_gene = exp.(vec(sum(lc, dims=1) ./ n_s))  # n_genes
    # Ratio: count / geomean for each (sample, gene)
    r = (K .+ 1.0) ./ gm_per_gene'  # n_samples × n_genes
    # Median ratio per sample (across genes)
    s = vec(mapslices(row -> (sr = sort(row); sr[(length(sr)+1)÷2]), r, dims=2))  # n_samples
    s ./= exp(sum(log, s) / n_s)  # normalize so geometric mean = 1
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
             n_em::Int=3, min_count::Float64=10.0,
             σ_anchor::Float64=1.0, pi_prior::Float64=15.0)

    ng_total = size(counts, 2)
    K_all = Float64.(counts)
    dose_raw = _get_column(design, model.dose.column)

    # --- Separate reference and active samples ---
    if !isnothing(model.reference)
        # Find which column distinguishes constructs
        # Look for a column where model.reference appears
        construct_col = nothing
        for (k, v) in (design isa NamedTuple ? pairs(design) : design)
            if any(String(model.reference) .== string.(v))
                construct_col = k; break
            end
        end
        isnothing(construct_col) && error("Reference $(model.reference) not found in design columns")

        col_vals = string.(_get_column(design, construct_col))
        ref_str = String(model.reference)
        ref_mask = col_vals .== ref_str
        act_mask = .!ref_mask

        K_act = K_all[act_mask, :]
        K_ref = K_all[ref_mask, :]
        doses_act = Float64.(dose_raw[act_mask])
        doses_ref = Float64.(dose_raw[ref_mask])
        log_doses = model.dose.transform.(doses_act)

        println("Active: $(sum(act_mask)) samples, Reference: $(sum(ref_mask)) samples")
    else
        K_act = K_all
        K_ref = nothing
        doses_act = Float64.(dose_raw)
        log_doses = model.dose.transform.(doses_act)
        println("No reference construct. $(size(K_all, 1)) samples.")
    end

    ns = size(K_act, 1)

    # --- Size factors ---
    sf_act = _compute_sf(K_act)
    sf_ref = !isnothing(K_ref) ? _compute_sf(K_ref) : nothing

    # --- Reference means ---
    log_ref = nothing
    if !isnothing(K_ref)
        unique_mois = sort(unique(doses_ref))
        log_ref = zeros(ng_total, ns)
        for g in 1:ng_total, moi in unique_mois
            mk = doses_ref .== moi
            d = max(sum(K_ref[mk, g] ./ sf_ref[mk]) / sum(mk), 0.1)
            for (i, mi) in enumerate(doses_act)
                mi == moi && (log_ref[g, i] = log(d))
            end
        end
    end

    # --- Dispersions ---
    if isnothing(dispersions)
        baseMeans = Float64[sum(K_act[i, j] / sf_act[i] for i in 1:ns) / ns for j in 1:ng_total]
        α = Float64[4.0 / max(baseMeans[j], 1) + 0.1 for j in 1:ng_total]
    else
        α = dispersions
        baseMeans = Float64[sum(K_act[i, j] / sf_act[i] for i in 1:ns) / ns for j in 1:ng_total]
    end
    phis = 1.0 ./ α

    # --- Filter ---
    ctrl = doses_act .== minimum(doses_act)
    ctrl_mean = Float64[sum(K_act[i, j] for i in findall(ctrl)) / sum(ctrl) for j in 1:ng_total]
    gene_mask = ctrl_mean .>= min_count
    if !isnothing(dispersions)
        gene_mask .&= (dispersions .> 0)
    end
    fi = findall(gene_mask); nf = length(fi)
    gnames = isnothing(gene_names) ? ["gene_$j" for j in 1:ng_total] : gene_names
    gnf = gnames[fi]

    println("Filtered: $nf / $ng_total genes")

    cf = K_act[:, fi]'  # nf × ns (gene × sample)
    lrf = !isnothing(log_ref) ? log_ref[fi, :] : nothing
    phf = phis[fi]

    # =========================================================================
    # Target-anchored EC50/Hill from ratio crossing
    # =========================================================================
    target_ec50 = _median(log_doses)  # default: middle of dose range
    target_loghill = 0.0              # default: Hill = 1

    if !isempty(model.targets)
        mech_name, target_gene_sym = first(model.targets)
        target_gene = String(target_gene_sym)
        tidx = findfirst(==(target_gene), gnf)
        if !isnothing(tidx)
            println("\n--- Target gene: $target_gene (anchors $mech_name) ---")
            unique_d = sort(unique(doses_act))
            ratios = Float64[]; ld_u = Float64[]
            for moi in unique_d
                mk = doses_act .== moi
                mean_a = sum(cf[tidx, mk] ./ sf_act[mk]) / sum(mk)
                mean_r = !isnothing(lrf) ? exp(lrf[tidx, findfirst(mk)]) : mean_a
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
            println("Warning: target gene $target_gene not found, using median dose for EC50")
        end
    end

    # =========================================================================
    # Null LLs: offset + slope (Adam 100 steps)
    # =========================================================================
    println("\nComputing null LLs...")
    null_lls = zeros(nf)
    Threads.@threads for j in 1:nf
        x = [0.0, 0.0]
        gf = (g, p) -> begin
            g .= 0.0
            for i in 1:ns
                base = !isnothing(lrf) ? lrf[j, i] : log(max(baseMeans[fi[j]], 0.1))
                mu = max(exp(base + p[1] + p[2]*log_doses[i]) * sf_act[i], 0.01)
                r = phf[j] * (cf[j, i] - mu) / (phf[j] + mu)
                g[1] -= r; g[2] -= r * log_doses[i]
            end
            g[1] += p[1]; g[2] += p[2] / 0.25  # slope ~ N(0, 0.5)
        end
        _adam!(gf, x; n_steps=100)
        ll = 0.0
        for i in 1:ns
            base = !isnothing(lrf) ? lrf[j, i] : log(max(baseMeans[fi[j]], 0.1))
            mu = max(exp(base + x[1] + x[2]*log_doses[i]) * sf_act[i], 0.01)
            ll += nb_logpmf(cf[j, i], mu, phf[j])
        end
        null_lls[j] = ll
    end

    # =========================================================================
    # EM: sigmoid with target-anchored prior
    # =========================================================================
    hypers = Float64[target_ec50, 0.5, target_loghill, 0.3]
    π_val = pi_prior / nf
    params = zeros(nf, 4)  # offset, raw_emax, z_ec50, z_hill
    sig_lls = zeros(nf)
    pips = zeros(nf)

    println("\nRunning EM ($n_em iterations, $nf genes)...")
    @printf("  Prior: EC50≈%.0f  Hill≈%.2f  π=%.5f\n", 2^hypers[1]-1, exp(hypers[3]), π_val)

    for em in 1:n_em
        h = hypers
        # E-step: fit each gene
        Threads.@threads for j in 1:nf
            x = params[j, :]
            gf = (g, p) -> begin
                off, re, ze, zh = p
                le = -_softplus(re); lec = h[1]+h[2]*ze; hi = exp(h[3]+h[4]*zh); sr = _sigmoid(re)
                g .= 0.0
                for i in 1:ns
                    base = !isnothing(lrf) ? lrf[j, i] : log(max(baseMeans[fi[j]], 0.1))
                    fr = _sigmoid(hi*(log_doses[i]-lec))
                    mu = max(exp(base + off + fr*le) * sf_act[i], 0.01)
                    r = phf[j]*(cf[j,i]-mu)/(phf[j]+mu); df = fr*(1-fr)
                    g[1] -= r; g[2] -= r*fr*(-sr)
                    g[3] -= r*le*df*(-hi)*h[2]; g[4] -= r*le*df*(log_doses[i]-lec)*hi*h[4]
                end
                g[1] += off; g[2] += (le+1)/2.25*(-sr); g[3] += ze; g[4] += zh
            end
            _adam!(gf, x; n_steps=200)
            params[j, :] .= x

            # Data LL
            off, re, ze, zh = x
            le = -_softplus(re); lec = h[1]+h[2]*ze; hi = exp(h[3]+h[4]*zh)
            ll = 0.0
            for i in 1:ns
                base = !isnothing(lrf) ? lrf[j, i] : log(max(baseMeans[fi[j]], 0.1))
                fr = _sigmoid(hi*(log_doses[i]-lec))
                mu = max(exp(base + off + fr*le) * sf_act[i], 0.01)
                ll += nb_logpmf(cf[j, i], mu, phf[j])
            end
            sig_lls[j] = ll
        end

        # PIPs
        for j in 1:nf
            lw_n = log(1-π_val) + null_lls[j]
            lw_s = log(π_val) + sig_lls[j]
            mx = max(lw_n, lw_s)
            pips[j] = exp(lw_s - mx) / (exp(lw_n - mx) + exp(lw_s - mx))
        end

        # M-step with target anchor
        w = pips ./ max(sum(pips), 1e-10)
        n_eff = sum(pips)
        lec = hypers[1] .+ hypers[2] .* params[:, 3]
        lhi = hypers[3] .+ hypers[4] .* params[:, 4]

        prior_prec = 1.0 / σ_anchor^2
        data_mu_ec50 = sum(w .* lec)
        data_mu_hill = sum(w .* lhi)
        nme = (n_eff * data_mu_ec50 + prior_prec * target_ec50) / (n_eff + prior_prec)
        nmh = (n_eff * data_mu_hill + prior_prec * target_loghill) / (n_eff + prior_prec)
        nse = clamp(sqrt(sum(w .* (lec .- nme).^2)), 0.2, 1.5)
        nsh = clamp(sqrt(sum(w .* (lhi .- nmh).^2)), 0.1, 1.0)

        params[:, 3] .= (lec .- nme) ./ nse
        params[:, 4] .= (lhi .- nmh) ./ nsh
        hypers = [nme, nse, nmh, nsh]

        @printf("  EM %d: EC50≈%.0f Hill≈%.2f PIP>0.5=%d (n_eff=%.1f)\n",
                em, 2^hypers[1]-1, exp(hypers[3]), sum(pips .> 0.5), n_eff)
    end

    FitResult(pips, params, hypers, π_val, α[fi], sf_act, baseMeans[fi],
              gene_mask, gnf, null_lls, sig_lls, target_ec50, target_loghill)
end
