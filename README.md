# LongTails.jl

![Long Tailed Lizard](./takydromus_sexlineatus.jpg)

A native-Julia reimplementation of the **DESeq2** workflow for bulk RNA-seq
differential expression analysis, with a small formula DSL, allocation-free
multithreaded internals, and outputs validated gene-by-gene against R DESeq2.

DESeq2 fits per-gene negative-binomial GLMs and stabilizes the dispersion
estimates by shrinking them toward a mean–dispersion trend, which lets NB GLMs be
fit reliably on noisy data with few replicates. LongTails reproduces that pipeline
(size factors → dispersions → Wald/LRT → shrinkage → filtering) and adds a couple
of things DESeq2's Python port (PyDESeq2 0.3.5) doesn't have.

## Quickstart

```julia
using LongTails

# K: genes × samples raw count matrix; coldata: per-sample covariates
res = @deg begin
    counts   = K
    samples  = coldata                      # NamedTuple or DataFrame
    design   = ~ batch + condition          # +, *, : interactions; continuous covariates OK
    contrast = condition => (treated, control)
    test     = Wald                         # or LRT(reduced = ~ batch)
    shrink   = true                         # apeGLM LFC shrinkage (optional)
end

res                # table: gene, baseMean, log2FoldChange, lfcSE, stat, pvalue, padj
```

Everything is also available functionally — `deg(K, coldata; design=[:batch,:condition], …)`,
`vst(K)`, `estimate_dispersions(K, X, sf)`, `estimate_size_factors(K)` — and there is
a `@vst` block macro for the variance-stabilizing transform.

## What's implemented (and validated vs R DESeq2)

| Step | Notes | Concordance vs R |
|---|---|---|
| Median-of-ratios size factors | `stabilize` option | match to ~1e-15 |
| Gene-wise NB dispersion (Cox-Reid) + parametric trend + MAP shrinkage | incl. `trigamma((m-p)/2)` prior variance | 99.9% within 5% |
| Fast Gamma-Poisson dispersion (`fitType=:glmgampoi`) | loc-median trend + quasi-likelihood EB shrinkage; faster than parametric | corr 0.996 vs R glmGamPoi |
| Negative-binomial Wald test | | stat corr 0.9999 |
| Likelihood-ratio test (LRT) | `test = LRT(reduced = ~ …)` | — |
| apeGLM LFC shrinkage | adaptive Cauchy prior (Zhu 2019) | log2FC corr ≈ 1.0 |
| Cook's-distance outlier handling | robust-MoM dispersion | NA set 100% |
| Outlier **replacement + refit** (≥ `min_replicates_for_replace`) | DESeq2 default | Cook's-NA 0/0 |
| Independent filtering of `padj` | baseMean quantile sweep | calls 100% |
| Variance-stabilizing transform | `vst()` / `@vst` | corr 1.0 |
| Multi-factor categorical + continuous covariates + interactions | | up/none/down class 100% |
| Input validation | non-integer / negative / NaN counts, rank-deficient or under-replicated designs, bad contrasts | — |

The R-comparison harnesses live in `benchmark/validate/` (require R with `DESeq2` +
`apeglm`); `parity_summary.jl` reproduces the PyDESeq2-Fig-1A-style up/none/down table.

## Performance

The per-gene hot path (NB log-posterior, gradient, IRLS) is allocation-free —
preallocated per-thread scratch + hand-rolled small-matrix Cholesky — and the gene
loop is threaded. On 38k genes × 72 samples it runs ~14× faster than R DESeq2 on
6 cores, and scales ~5× from 1→6 threads.

## Parity status

At or above **PyDESeq2 0.3.5** (the *Bioinformatics* Application Note baseline), and
ahead of it on continuous covariates, LRT, interactions, and speed.

Both `fitType` options DESeq2 users reach for are here: `:parametric` (default) and
`:glmgampoi` (the fast Gamma-Poisson path, validated to corr 0.996 vs R's glmGamPoi).
Remaining gaps vs the full DESeq2 superset: `ashr`/`normal` shrinkage (apeGLM only),
`local`/`mean` `fitType` fallbacks, `rlog`, normalization-factor matrices, and
per-observation weights.

## Tests

```julia
using Pkg; Pkg.test("LongTails")     # 1000+ tests, CI-friendly (no R needed)
```

The suite (`test/test_core.jl`, `test_dispersion.jl`, `test_deg.jl`) covers the
linear-algebra primitives, gradient consistency, dispersion/DEG recovery on
simulated data, the DSL, and input validation. The R-based DESeq2 concordance checks
are in `benchmark/validate/`.
