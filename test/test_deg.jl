# Differential-expression interface: formula parsing, design matrix, Wald, LRT, BH, macro.
using LongTails, Test, Random, Statistics
const LT = LongTails

@testset "Formula parsing" begin
    @test LT._formula_terms(:(~batch + condition)) == [[:batch], [:condition]]
    @test LT._formula_terms(:(~(batch + condition))) == [[:batch], [:condition]]
    @test LT._formula_terms(:(~condition)) == [[:condition]]
    @test LT._formula_terms(:(~0 + condition)) == [[:condition]]
    @test LT._formula_has_intercept(:(~batch + condition))
    @test !LT._formula_has_intercept(:(~0 + condition))
    @test !LT._formula_has_intercept(:(~condition - 1))
    @test LT._parse_contrast(:(condition => (treated, control))) == (:condition, "treated", "control")
    @test LT._parse_contrast(:(group => ("hi", "lo"))) == (:group, "hi", "lo")
end

@testset "Design matrix" begin
    samples = (batch = ["A", "B", "A", "B"], dose = [0.0, 1.0, 2.0, 3.0],
               condition = ["ctrl", "ctrl", "trt", "trt"])
    # categorical batch (ref=A) + numeric dose, with intercept
    X, names = LT._design_matrix(samples, [[:batch], [:dose]], true, 4)
    @test names == ["(Intercept)", "batch: B", "dose"]
    @test X[:, 1] == ones(4)
    @test X[:, 2] == [0.0, 1.0, 0.0, 1.0]      # B indicator
    @test X[:, 3] == [0.0, 1.0, 2.0, 3.0]
    # reference override: den="trt" makes "condition: ctrl" the coefficient
    X2, names2 = LT._design_matrix(samples, [[:condition]], true, 4;
                                   refs = Dict(:condition => "trt"))
    @test names2 == ["(Intercept)", "condition: ctrl"]
    # no intercept
    X3, names3 = LT._design_matrix(samples, [[:dose]], false, 4)
    @test names3 == ["dose"] && size(X3, 2) == 1
end

@testset "Benjamini–Hochberg" begin
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    adj = LT._bh(p)
    @test all(adj .>= p)                      # padj ≥ p
    @test issorted(adj[sortperm(p)])          # monotone in p-order
    @test all(adj .<= 1.0)
    @test adj[1] ≈ 0.01 atol=1e-12            # 0.001 * 10 / 1
    # NaN p-values pass through
    adj2 = LT._bh([0.01, NaN, 0.5])
    @test isnan(adj2[2]) && !isnan(adj2[1])
end

# Simulate a 2-group DEG dataset: first `n_de` genes up by `lfc` log2 in "treated".
function _sim_deg(rng; n_genes=300, n_de=20, per_group=6, lfc=1.0, disp=0.1)
    cond = repeat(["control", "treated"], inner=per_group)
    batch = repeat(["x", "y"], outer=per_group)
    n = length(cond)
    K = zeros(Int, n_genes, n)
    truth = falses(n_genes)
    for g in 1:n_genes
        base = 50.0 + rand(rng) * 350.0
        de = g <= n_de
        truth[g] = de
        for s in 1:n
            μ = base * (cond[s] == "treated" && de ? 2.0^lfc : 1.0)
            K[g, s] = LT.rand_negbin(rng, μ, disp)
        end
    end
    return K, (condition = cond, batch = batch), truth
end

@testset "Wald test recovers DE genes" begin
    rng = MersenneTwister(2024)
    K, samples, truth = _sim_deg(rng; n_genes=300, n_de=20, per_group=8, lfc=1.0)
    res = deg(K, samples; design = [:batch, :condition], intercept = true,
              contrast = (factor = :condition, num = "treated", den = "control"),
              test = :Wald)
    @test res isa DEGResult && length(res) == 300
    # DE genes log2FC ≈ +1
    @test mean(res.log2FoldChange[truth]) ≈ 1.0 atol=0.2
    # discrimination: DE genes far more significant than nulls
    @test mean(res.padj[truth] .< 0.05) > 0.8
    @test mean(res.padj[.!truth] .< 0.05) < 0.05
    # AUC-like: most-significant 20 are mostly true
    top20 = sortperm(res.pvalue)[1:20]
    @test sum(truth[top20]) >= 16
end

@testset "Contrast direction flips log2FC sign" begin
    rng = MersenneTwister(5)
    K, samples, _ = _sim_deg(rng; n_genes=80, n_de=10, lfc=1.0)
    fwd = deg(K, samples; design = [:condition],
              contrast = (factor = :condition, num = "treated", den = "control"), test = :Wald)
    rev = deg(K, samples; design = [:condition],
              contrast = (factor = :condition, num = "control", den = "treated"), test = :Wald)
    @test fwd.log2FoldChange ≈ -rev.log2FoldChange atol=1e-6
    @test fwd.pvalue ≈ rev.pvalue atol=1e-8         # p-values invariant to direction
end

@testset "LRT agrees with Wald on calls" begin
    rng = MersenneTwister(31)
    K, samples, truth = _sim_deg(rng; n_genes=200, n_de=15, per_group=8, lfc=1.2)
    wald = deg(K, samples; design = [:batch, :condition],
               contrast = (factor = :condition, num = "treated", den = "control"), test = :Wald)
    lrt = deg(K, samples; design = [:batch, :condition], reduced = [:batch],
              contrast = (factor = :condition, num = "treated", den = "control"), test = :LRT)
    @test lrt.test == :LRT
    # the two tests should largely agree on significance
    @test mean((wald.padj .< 0.05) .== (lrt.padj .< 0.05)) > 0.9
    @test mean(lrt.padj[truth] .< 0.05) > 0.8
end

@testset "Interactions and n-level designs" begin
    @test LT._formula_terms(:(~a*b)) == [[:a], [:b], [:a, :b]]
    @test LT._formula_terms(:(~a:b)) == [[:a, :b]]
    @test LT._formula_terms(:(~a + b*c)) == [[:a], [:b], [:c], [:b, :c]]
    # 3-level factor → 2 dummies; interaction → product columns
    s = (g = ["lo", "mid", "hi", "lo", "mid", "hi"], t = ["A", "A", "A", "B", "B", "B"])
    X, nm = LT._design_matrix(s, [[:g], [:t], [:g, :t]], true, 6)
    @test nm == ["(Intercept)", "g: lo", "g: mid", "t: B", "g: lo & t: B", "g: mid & t: B"]
    @test size(X) == (6, 6)
    @test X[:, 5] == X[:, 2] .* X[:, 4]        # "g: lo & t: B" = product of main dummies
    @test X[:, 6] == X[:, 3] .* X[:, 4]        # "g: mid & t: B"
end

@testset "VST is monotone and well-defined" begin
    rng = MersenneTwister(8)
    K = zeros(Int, 200, 8)
    for g in 1:200, s in 1:8
        K[g, s] = LT.rand_negbin(rng, 20.0 + g, 0.1)
    end
    V = vst(K)
    @test size(V) == (200, 8) && all(isfinite, V)
    # within a sample, higher counts map to higher VST values
    j = 1; o = sortperm(K[:, j])
    @test issorted(V[o, j])
end

@testset "apeGLM shrinks toward zero" begin
    rng = MersenneTwister(9)
    K, samples, truth = _sim_deg(rng; n_genes=300, n_de=20, per_group=8, lfc=1.0)
    mle = deg(K, samples; design=[:condition],
              contrast=(factor=:condition, num="treated", den="control"))
    shr = deg(K, samples; design=[:condition],
              contrast=(factor=:condition, num="treated", den="control"), shrink=true)
    # null genes shrink more than DE genes; DE genes keep most of their signal & sign
    @test mean(abs.(shr.log2FoldChange[.!truth])) < mean(abs.(mle.log2FoldChange[.!truth]))
    @test mean(abs.(shr.log2FoldChange[truth])) > 0.5
    @test all(sign.(shr.log2FoldChange[truth]) .== sign.(mle.log2FoldChange[truth]))
    @test shr.pvalue == mle.pvalue              # shrinkage keeps the test p-values
end

@testset "Cook's distance flags an injected outlier" begin
    rng = MersenneTwister(10)
    per = 4
    cond = repeat(["a", "b"], inner=per); samples = (condition = cond,)
    K = zeros(Int, 100, 2per)
    for g in 1:100, s in 1:2per
        K[g, s] = LT.rand_negbin(rng, 200.0, 0.05)
    end
    K[1, 1] = 500_000                            # gross outlier in gene 1
    res = deg(K, samples; design=[:condition],
              contrast=(factor=:condition, num="b", den="a"), cooks=true, independent=false)
    @test isnan(res.pvalue[1])                   # flagged → NA
    @test count(isnan, res.pvalue) < 5           # most genes unaffected
end

@testset "Outlier replacement (≥ minrep reps)" begin
    rng = MersenneTwister(12)
    per = 8                                   # ≥ min_replicates_for_replace (7)
    cond = repeat(["a", "b"], inner=per); samples = (condition = cond,)
    K = zeros(Int, 80, 2per)
    for g in 1:80, s in 1:2per
        K[g, s] = LT.rand_negbin(rng, 200.0, 0.05)
    end
    K[1, 1] = 500_000                         # gross outlier in a replaceable cell
    ctr = (factor=:condition, num="b", den="a")
    rep = deg(K, samples; design=[:condition], contrast=ctr)                 # replace=true (default)
    nofix = deg(K, samples; design=[:condition], contrast=ctr, replace=false)
    @test !isnan(rep.pvalue[1])               # outlier replaced + refit → keeps a p-value
    @test isnan(nofix.pvalue[1])              # without replacement → NA'd
    @test count(isnan, rep.pvalue) < count(isnan, nofix.pvalue)
end

@testset "@deg macro == functional deg()" begin
    rng = MersenneTwister(7)
    K, samples, _ = _sim_deg(rng; n_genes=120, n_de=10)
    genes = ["g$i" for i in 1:120]
    viamacro = @deg begin
        counts   = K
        samples  = samples
        design   = ~ batch + condition
        contrast = condition => (treated, control)
        test     = Wald
        genes    = genes
    end
    viafunc = deg(K, samples; design = [:batch, :condition], intercept = true,
                  contrast = (factor = :condition, num = "treated", den = "control"),
                  test = :Wald, genes = genes)
    @test isequal(viamacro.log2FoldChange, viafunc.log2FoldChange)   # isequal: NaN == NaN
    @test isequal(viamacro.pvalue, viafunc.pvalue)
    @test viamacro.gene == genes
end

@testset "fitType=:glmgampoi in deg / @deg" begin
    rng = MersenneTwister(13)
    K, samples, truth = _sim_deg(rng; n_genes=200, n_de=15, per_group=6, lfc=1.0)
    ctr = (factor=:condition, num="treated", den="control")
    r = deg(K, samples; design=[:condition], contrast=ctr, fitType=:glmgampoi)
    @test r isa DEGResult
    @test mean(r.padj[truth] .< 0.05) > 0.7              # still recovers DE genes
    m = @deg begin
        counts   = K
        samples  = samples
        design   = ~ condition
        contrast = condition => (treated, control)
        fitType  = glmgampoi
    end
    @test isequal(m.log2FoldChange, r.log2FoldChange)    # bare-symbol fitType in the DSL
end

@testset "Input validation" begin
    rng = MersenneTwister(3)
    K, samples, _ = _sim_deg(rng; n_genes=50, n_de=5, per_group=4)
    ctr = (factor=:condition, num="treated", den="control")
    @test deg(K, samples; design=[:condition], contrast=ctr) isa DEGResult   # valid passes

    # bad counts
    Kneg = copy(K); Kneg[1,1] = -5
    @test_throws ErrorException deg(Kneg, samples; design=[:condition], contrast=ctr)
    Kf = Float64.(K); Kf[1,1] = 3.5                          # non-integer (e.g. normalized)
    @test_throws ErrorException deg(Kf, samples; design=[:condition], contrast=ctr)
    Kn = Float64.(K); Kn[2,2] = NaN
    @test_throws ErrorException estimate_size_factors(permutedims(Kn))

    # bad design / samples
    @test_throws ErrorException deg(K, samples; design=[:nonexistent], contrast=ctr)
    badlen = (condition = vcat(samples.condition, "treated"),)
    @test_throws ErrorException deg(K, badlen; design=[:condition])
    dup = (a = samples.condition, b = samples.condition)     # collinear → rank-deficient
    @test_throws ErrorException deg(K, dup; design=[:a, :b])
    Ksmall = K[:, 1:2]                                       # m == p, no residual df
    @test_throws ErrorException deg(Ksmall, (condition=["control","treated"],); design=[:condition])

    # bad contrast
    @test_throws ErrorException deg(K, samples; design=[:condition],
        contrast=(factor=:condition, num="nope", den="control"))
    @test_throws ErrorException deg(K, samples; design=[:condition],
        contrast=(factor=:condition, num="treated", den="treated"))

    # mismatched gene labels / size factors
    @test_throws ErrorException deg(K, samples; design=[:condition], contrast=ctr, genes=["g1","g2"])
    n = size(K, 2)
    @test_throws ErrorException estimate_dispersions(permutedims(Float64.(K)), ones(n,1), fill(-1.0, n))
end

@testset "DSL exposes shrink / filtering / @vst" begin
    rng = MersenneTwister(11)
    K, samples, _ = _sim_deg(rng; n_genes=150, n_de=12)
    # shrink + alpha through the macro == functional deg()
    m = @deg begin
        counts   = K
        samples  = samples
        design   = ~ condition
        contrast = condition => (treated, control)
        shrink   = true
        alpha    = 0.05
    end
    f = deg(K, samples; design=[:condition],
            contrast=(factor=:condition, num="treated", den="control"),
            shrink=true, alpha=0.05)
    @test isequal(m.log2FoldChange, f.log2FoldChange)
    @test isequal(m.padj, f.padj)
    # disabling Cook's / independent filtering flows through
    nofilt = @deg begin
        counts = K; samples = samples; design = ~ condition
        contrast = condition => (treated, control); cooks = false; independent = false
    end
    @test count(isnan, nofilt.pvalue) == 0     # no Cook's NA
    # @vst macro == vst() function
    @test @vst(begin counts = K end) == vst(K)
    # unknown key is rejected
    @test_throws Exception macroexpand(@__MODULE__,
        :(@deg begin counts = K; samples = samples; design = ~condition; bogus = 1 end))
end
