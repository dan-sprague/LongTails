#!/usr/bin/env julia
# CHARM Off-Target Detection TUI
#
# Usage: julia --threads=auto app/charm_tui/main.jl
#
# Screens:
#   1. Setup: specify data paths, constructs, target gene
#   2. Shapes: explore NMF factors + CHARM sigmoid interactively
#   3. Results: PIP-ranked gene list with dose-response traces

using Tachikoma
using Statistics: mean
using Printf: @sprintf
push!(LOAD_PATH, joinpath(@__DIR__, "..", ".."))
using LongTails

include(joinpath(@__DIR__, "..", "..", "benchmark", "load_pmjtdj.jl"))

# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════

@kwdef mutable struct CharmApp <: Model
    quit::Bool = false
    tick::Int = 0
    tq::TaskQueue = TaskQueue()

    # Screen: :setup, :shapes, :results
    screen::Symbol = :setup

    # Setup fields
    setup_field::Int = 1        # which field is focused (1-6)
    target_gene::String = "PRNP"

    # Loaded data
    data::Union{Nothing, CharmData} = nothing
    dm_act::Union{Nothing, Matrix{Float64}} = nothing
    dm_ref::Union{Nothing, Matrix{Float64}} = nothing

    # NMF
    nmf::Union{Nothing, NMFResult} = nothing

    # Sigmoid
    sigmoid::Union{Nothing, SigmoidFit} = nothing

    # EM results
    em::Union{Nothing, EMResult} = nothing

    # Shape screen state
    shape_tab::Int = 1          # 1=NMF, 2=CHARM
    nmf_factor::Int = 1         # selected NMF factor
    gene_scroll::Int = 0

    # Results screen state
    hit_selected::Int = 1
    hit_scroll::Int = 0
    charm_hits::Vector{Int} = Int[]  # indices into fi

    # Status
    status::String = "Press Enter to load PMJTDJ data"
    task_running::Bool = false
end

Tachikoma.should_quit(m::CharmApp) = m.quit
Tachikoma.task_queue(m::CharmApp) = m.tq

# ══════════════════════════════════════════════════════════════════════════════
# Update
# ══════════════════════════════════════════════════════════════════════════════

function Tachikoma.update!(m::CharmApp, evt::Event)
    if evt isa KeyEvent
        # Global keys
        evt.key == :escape && m.screen == :setup && (m.quit = true; return)
        if evt.key == :char && evt.char == 'q' && m.screen != :setup
            m.quit = true; return
        end

        # Screen navigation
        if evt.key == :f1; m.screen = :setup; return; end
        if evt.key == :f2 && m.data !== nothing; m.screen = :shapes; return; end
        if evt.key == :f3 && m.em !== nothing; m.screen = :results; return; end

        # Dispatch to screen
        if m.screen == :setup
            _update_setup!(m, evt)
        elseif m.screen == :shapes
            _update_shapes!(m, evt)
        elseif m.screen == :results
            _update_results!(m, evt)
        end
    elseif evt isa TaskEvent
        _handle_task!(m, evt)
    end
end

function _update_setup!(m::CharmApp, evt::KeyEvent)
    if evt.key == :enter && !m.task_running
        m.task_running = true
        m.status = "Loading data..."
        spawn_task!(m.tq, :load) do
            _load_pmjtdj_data(m.target_gene)
        end
    end
end

function _update_shapes!(m::CharmApp, evt::KeyEvent)
    if evt.key == :tab
        m.shape_tab = m.shape_tab == 1 ? 2 : 1
    elseif evt.key == :up
        if m.shape_tab == 1
            m.nmf_factor = max(1, m.nmf_factor - 1)
        end
    elseif evt.key == :down
        if m.shape_tab == 1 && m.nmf !== nothing
            m.nmf_factor = min(size(m.nmf.H, 1), m.nmf_factor + 1)
        end
    elseif evt.key == :enter && !m.task_running && m.nmf !== nothing
        m.task_running = true
        m.status = "Running mixture model..."
        # Capture what we need
        data = m.data
        charm_shape = m.sigmoid.f_shape
        tox_shape = m.nmf.H[1, :]  # primary tox factor
        spawn_task!(m.tq, :em) do
            em_mixture(data, charm_shape, tox_shape; n_em=5)
        end
    end
end

function _update_results!(m::CharmApp, evt::KeyEvent)
    if evt.key == :up
        m.hit_selected = max(1, m.hit_selected - 1)
    elseif evt.key == :down
        m.hit_selected = min(length(m.charm_hits), m.hit_selected + 1)
    end
end

function _handle_task!(m::CharmApp, evt::TaskEvent)
    m.task_running = false
    if evt.id == :load
        if evt.value isa Exception
            m.status = "Error: $(evt.value)"
        else
            data, dm_act, dm_ref, nmf, sigmoid = evt.value
            m.data = data
            m.dm_act = dm_act
            m.dm_ref = dm_ref
            m.nmf = nmf
            m.sigmoid = sigmoid
            m.screen = :shapes
            m.status = "Data loaded. $(length(data.fi)) genes. Press Enter to run analysis."
        end
    elseif evt.id == :em
        if evt.value isa Exception
            m.status = "EM error: $(evt.value)"
        else
            m.em = evt.value
            # Build hit list
            m.charm_hits = findall(m.em.pip_charm .> 0.5)
            sort!(m.charm_hits, by=i -> -m.em.pip_charm[i])
            m.hit_selected = 1
            m.screen = :results
            n95 = count(m.em.pip_charm .> 0.95)
            m.status = "Done! $(length(m.charm_hits)) CHARM hits ($(n95) at PIP>0.95)"
        end
    end
end

# ══════════════════════════════════════════════════════════════════════════════
# Data loading task
# ══════════════════════════════════════════════════════════════════════════════

function _load_pmjtdj_data(target_gene::String)
    lut = load_lut()
    gene_ids, gene_names, count_cols, col_nums, lines = load_expression()
    disp_map = load_dispersions()

    act_nums = sort([n for (n,s) in lut if s.construct == "PRNP173"])
    ref_nums = sort([n for (n,s) in lut if s.construct == "PRNP183"])
    K_act = build_count_matrix(act_nums, col_nums, count_cols, lines)
    K_ref = build_count_matrix(ref_nums, col_nums, count_cols, lines)
    doses_act = Float64[lut[n].moi for n in act_nums]
    doses_ref = Float64[lut[n].moi for n in ref_nums]

    unique_doses = sort(unique(doses_act))
    logdoses = log2.(unique_doses .+ 1.0)
    dose_groups_act = [findall(doses_act .== d) for d in unique_doses]
    dose_groups_ref = [findall(doses_ref .== d) for d in unique_doses]
    n_reps = length(dose_groups_act[1])

    sf_act = estimate_size_factors(round.(Int, K_act))
    sf_ref = estimate_size_factors(round.(Int, K_ref))

    ctrl_idx = findall(doses_act .== 0.0)
    fi = Int[]
    for j in 1:length(gene_ids)
        mean(K_act[i, j] for i in ctrl_idx) >= 10 || continue
        haskey(disp_map, gene_ids[j]) || continue
        push!(fi, j)
    end
    dispersions = Float64[disp_map[gene_ids[gi]] for gi in fi]

    data = CharmData(K_act, K_ref, sf_act, sf_ref, doses_act, doses_ref,
                     unique_doses, logdoses, dose_groups_act, dose_groups_ref,
                     gene_ids, gene_names, fi, dispersions, n_reps)

    dm_act = dose_level_means(K_act, sf_act, dose_groups_act)
    dm_ref = dose_level_means(K_ref, sf_ref, dose_groups_ref)

    # Fit target gene
    target_idx = findfirst(==(target_gene), gene_names)
    target_fi = findfirst(==(target_idx), fi)
    sigmoid = fit_charm_shape(data, target_fi)

    # NMF on reference
    nmf = learn_tox_shapes(data; K=2)

    return (data, dm_act, dm_ref, nmf, sigmoid)
end

# ══════════════════════════════════════════════════════════════════════════════
# View
# ══════════════════════════════════════════════════════════════════════════════

function Tachikoma.view(m::CharmApp, f::Frame)
    m.tick += 1
    buf = f.buffer

    if m.screen == :setup
        _view_setup(m, f)
    elseif m.screen == :shapes
        _view_shapes(m, f)
    elseif m.screen == :results
        _view_results(m, f)
    end

    # Status bar at bottom
    fy = bottom(f.area)
    nav = m.data === nothing ? "[Enter]load [Esc]quit" :
          m.em === nothing ? "[F1]setup [F2]shapes [Enter]run [q]quit" :
          "[F1]setup [F2]shapes [F3]results [q]quit"
    set_string!(buf, f.area.x + 1, fy, m.status, tstyle(:text_dim))
    set_string!(buf, right(f.area) - length(nav), fy, nav, tstyle(:text_dim, dim=true))
end

function _view_setup(m::CharmApp, f::Frame)
    buf = f.buffer
    outer = Block(title="CHARM Off-Target Detection", border_style=tstyle(:border),
                  title_style=tstyle(:title, bold=true))
    inner = render(outer, f.area, buf)

    y = inner.y + 1
    set_string!(buf, inner.x + 2, y, "Target gene: $(m.target_gene)", tstyle(:text, bold=true))
    y += 2
    set_string!(buf, inner.x + 2, y, "Data: PMJTDJ (SVGp12, PRNP173 vs PRNP183)", tstyle(:text))
    y += 1
    set_string!(buf, inner.x + 2, y, "6 doses × 6 replicates × 2 constructs", tstyle(:text_dim))
    y += 3

    if m.task_running
        si = mod1(m.tick ÷ 3, length(SPINNER_BRAILLE))
        set_char!(buf, inner.x + 2, y, SPINNER_BRAILLE[si], tstyle(:accent))
        set_string!(buf, inner.x + 4, y, m.status, tstyle(:accent))
    else
        set_string!(buf, inner.x + 2, y, "Press [Enter] to load data and compute shapes",
                    tstyle(:primary, bold=true))
    end
end

function _view_shapes(m::CharmApp, f::Frame)
    buf = f.buffer
    data = m.data
    data === nothing && return

    # Layout: left panel (30%) | right panel (70%)
    cols = split_layout(Layout(Horizontal, [Percent(30), Fill()]), f.area)
    length(cols) < 2 && return

    # Left: tabs + factor list
    left_block = Block(
        title = m.shape_tab == 1 ? "NMF Factors [Tab]" : "CHARM Shape [Tab]",
        border_style=tstyle(:border), title_style=tstyle(:title, bold=true))
    left_inner = render(left_block, cols[1], buf)

    if m.shape_tab == 1 && m.nmf !== nothing
        # NMF factor list
        y = left_inner.y
        for k in 1:size(m.nmf.H, 1)
            peak_d = argmax(m.nmf.H[k, :])
            label = "Factor $k (peak: $(Int(data.unique_doses[peak_d]/1000))k)"
            style = k == m.nmf_factor ? tstyle(:accent, bold=true) : tstyle(:text)
            marker = k == m.nmf_factor ? "▸ " : "  "
            set_string!(buf, left_inner.x, y, marker * label, style)
            y += 1
        end
        y += 1
        n_sig = length(m.nmf.sig_gene_indices)
        set_string!(buf, left_inner.x, y, "$(n_sig) dose-responsive", tstyle(:text_dim))
        set_string!(buf, left_inner.x, y+1, "genes in PRNP183", tstyle(:text_dim))

        y += 3
        if !m.task_running
            set_string!(buf, left_inner.x, y, "[Enter] Run Analysis", tstyle(:primary, bold=true))
        else
            si = mod1(m.tick ÷ 3, length(SPINNER_BRAILLE))
            set_char!(buf, left_inner.x, y, SPINNER_BRAILLE[si], tstyle(:accent))
            set_string!(buf, left_inner.x + 2, y, "Running EM...", tstyle(:accent))
        end
    elseif m.shape_tab == 2 && m.sigmoid !== nothing
        y = left_inner.y
        set_string!(buf, left_inner.x, y, "Target: $(m.target_gene)", tstyle(:text, bold=true))
        y += 2
        set_string!(buf, left_inner.x, y,
            @sprintf("EC50: %.0f MOI", 2^m.sigmoid.logec50 - 1), tstyle(:text))
        y += 1
        set_string!(buf, left_inner.x, y,
            @sprintf("Emax: %.3f", m.sigmoid.emax), tstyle(:text))
        y += 1
        set_string!(buf, left_inner.x, y, "Hill: 1.0 (fixed)", tstyle(:text_dim))
        y += 2
        set_string!(buf, left_inner.x, y, "Observed profile:", tstyle(:text_dim))
        y += 1
        for di in 1:length(data.unique_doses)
            set_string!(buf, left_inner.x, y,
                @sprintf("  %.0fk: %.3f", data.unique_doses[di]/1000, m.sigmoid.frac_observed[di]),
                tstyle(:text_dim))
            y += 1
        end
    end

    # Right: chart
    right_rows = split_layout(Layout(Vertical, [Fill(), Fixed(1)]), cols[2])
    length(right_rows) < 2 && return

    chart = _build_shape_chart(m)
    render(chart, right_rows[1], buf)
end

function _build_shape_chart(m::CharmApp)
    data = m.data
    logdoses = data.logdoses
    n_doses = length(logdoses)

    series = DataSeries[]

    # CHARM sigmoid
    if m.sigmoid !== nothing
        xs = range(logdoses[1], logdoses[end]; length=50)
        charm_pts = [(Float64(x), 1.0 + m.sigmoid.emax * sigmoid_at(x, m.sigmoid.logec50))
                     for x in xs]
        push!(series, DataSeries(charm_pts; label=" $(m.target_gene) fit ",
              style=tstyle(:primary), chart_type=chart_line))

        # PRNP observed points
        prnp_pts = [(logdoses[di], m.sigmoid.frac_observed[di]) for di in 1:n_doses]
        push!(series, DataSeries(prnp_pts; label=" $(m.target_gene) obs ",
              style=Style(fg=BLUE.c400), chart_type=chart_scatter))
    end

    # NMF factor shape
    if m.shape_tab == 1 && m.nmf !== nothing
        k = m.nmf_factor
        # Scale NMF factor to show as knockdown (1 - magnitude)
        factor_pts = [(logdoses[di], 1.0 - m.nmf.H[k, di]) for di in 1:n_doses]
        color = k == 1 ? tstyle(:error) : Style(fg=ORANGE.c400)
        push!(series, DataSeries(factor_pts; label=" Tox Factor $k ",
              style=color, chart_type=chart_line))

        # Top genes loading on this factor
        order = sortperm(m.nmf.W[:, k], rev=true)
        for rank in 1:min(5, length(order))
            gi_nmf = order[rank]
            gi_fi = m.nmf.sig_gene_indices[gi_nmf]
            gname = data.gene_names[data.fi[gi_fi]]
            frac = ref_normalized_profile(gi_fi, m.dm_act, m.dm_ref)
            pts = [(logdoses[di], frac[di]) for di in 1:n_doses]
            push!(series, DataSeries(pts; label=" $gname ",
                  style=Style(fg=RED.c300), chart_type=chart_line))
        end
    end

    Chart(series;
        block=Block(title="Dose-Response", border_style=tstyle(:border),
                    title_style=tstyle(:title)),
        x_label="MOI (log2)",
        y_label="Fraction of baseline",
        y_bounds=(0.0, 2.0),
        show_legend=true)
end

function _view_results(m::CharmApp, f::Frame)
    buf = f.buffer
    data = m.data
    em = m.em
    (data === nothing || em === nothing) && return

    cols = split_layout(Layout(Horizontal, [Percent(30), Fill()]), f.area)
    length(cols) < 2 && return

    # Left: hit list
    items = ListItem[]
    for (rank, idx) in enumerate(m.charm_hits)
        gname = data.gene_names[data.fi[idx]]
        pip = em.pip_charm[idx]
        label = @sprintf("%-12s PIP=%.3f", gname, pip)
        push!(items, ListItem(label, tstyle(:text)))
    end

    render(SelectableList(items;
        selected=m.hit_selected,
        offset=m.hit_scroll,
        block=Block(title="CHARM Hits (PIP>0.5: $(length(m.charm_hits)))",
                    border_style=tstyle(:border),
                    title_style=tstyle(:title, bold=true)),
        highlight_style=tstyle(:accent, bold=true),
        tick=m.tick,
    ), cols[1], buf)

    # Right: chart + summary
    right_rows = split_layout(Layout(Vertical, [Fill(), Percent(35)]), cols[2])
    length(right_rows) < 2 && return

    # Chart: selected gene + PRNP
    chart = _build_result_chart(m)
    render(chart, right_rows[1], buf)

    # Summary table
    if !isempty(m.charm_hits)
        idx = m.charm_hits[m.hit_selected]
        gname = data.gene_names[data.fi[idx]]

        summary_block = Block(title="$gname",
            border_style=tstyle(:border), title_style=tstyle(:accent, bold=true))
        si = render(summary_block, right_rows[2], buf)

        y = si.y
        set_string!(buf, si.x, y, @sprintf("PIP_charm: %.4f", em.pip_charm[idx]), tstyle(:primary, bold=true))
        y += 1
        set_string!(buf, si.x, y, @sprintf("PIP_tox:   %.4f", em.pip_tox[idx]), tstyle(:error))
        y += 1
        set_string!(buf, si.x, y, @sprintf("PIP_null:  %.4f", em.pip_null[idx]), tstyle(:text_dim))
        y += 1
        set_string!(buf, si.x, y, @sprintf("β_charm:   %.3f", em.beta_charm[idx]), tstyle(:text))
        y += 1
        set_string!(buf, si.x, y, @sprintf("β_tox:     %.3f", em.beta_tox[idx]), tstyle(:text))
        y += 2
        set_string!(buf, si.x, y,
            @sprintf("π = (null=%.3f, charm=%.3f, tox=%.3f)", em.pi_null, em.pi_charm, em.pi_tox),
            tstyle(:text_dim))
    end
end

function _build_result_chart(m::CharmApp)
    data = m.data
    logdoses = data.logdoses
    n_doses = length(logdoses)
    series = DataSeries[]

    # PRNP reference trace (faded)
    if m.sigmoid !== nothing
        prnp_pts = [(logdoses[di], m.sigmoid.frac_observed[di]) for di in 1:n_doses]
        push!(series, DataSeries(prnp_pts; label=" $(m.target_gene) ",
              style=Style(fg=BLUE.c300), chart_type=chart_line))
    end

    # Selected gene
    if !isempty(m.charm_hits)
        idx = m.charm_hits[m.hit_selected]
        gname = data.gene_names[data.fi[idx]]
        frac = ref_normalized_profile(idx, m.dm_act, m.dm_ref)
        pts = [(logdoses[di], frac[di]) for di in 1:n_doses]
        push!(series, DataSeries(pts; label=" $gname ",
              style=tstyle(:accent), chart_type=chart_line))

        # Fitted CHARM curve for this gene
        xs = range(logdoses[1], logdoses[end]; length=50)
        beta = m.em.beta_charm[idx]
        fit_pts = [(Float64(x), exp(beta * sigmoid_at(x, m.sigmoid.logec50)))
                   for x in xs]
        push!(series, DataSeries(fit_pts; label=" fit ",
              style=tstyle(:primary), chart_type=chart_line))
    end

    Chart(series;
        block=Block(title="Gene Dose-Response", border_style=tstyle(:border)),
        x_label="MOI (log2)",
        y_label="Fraction of baseline",
        y_bounds=(0.0, 2.0),
        show_legend=true)
end

# ══════════════════════════════════════════════════════════════════════════════
# Launch
# ══════════════════════════════════════════════════════════════════════════════

set_theme!(MOTOKO)
app(CharmApp(); fps=30)
