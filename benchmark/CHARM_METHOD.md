# CHARM Off-Target Detection: Method

## Overview

Two-stage pipeline for identifying CHARM (Cas13 Homing-Associated RNA Modification)
off-target genes from multi-dose, two-construct RNA-seq data.

**Stage 1: PRNP template test** — DESeq2 LRT with PRNP's dose-response as a 1-df
covariate. Identifies genes whose construct×dose interaction follows PRNP's specific
pattern.

**Stage 2: Empirical Bayes local FDR** — on the template coefficient z-scores.
Provides posterior probability of being a true CHARM hit.

**Stage 3 (optional): Hierarchical 3PL** — fit shared EC50 and per-gene emax on
confirmed hits to estimate CHARM potency.

---

## Stage 1: PRNP Template Test

### Data structure

- Two constructs: Active (PRNP173, has CHARM + AAV) and Reference (PRNP183, AAV only)
- 6 dose levels: 0, 500, 2000, 8000, 32000, 128000 MOI
- 6 biological replicates per dose per construct = 72 samples total
- ~17,000 expressed genes

### Template construction

Compute PRNP's reference-normalized log fold change at each dose:

```
template(d) = log2(mean_PRNP173(d) / mean_PRNP183(d))
```

This captures the CHARM-specific dose-response shape: near zero at low doses,
increasingly negative at high doses as CHARM knockdown saturates.

Values for this dataset:
- MOI 0: +0.07 (baseline, ~1:1 ratio)
- MOI 500: -0.27
- MOI 2000: -0.70
- MOI 8000: -1.32
- MOI 32000: -2.67
- MOI 128000: -4.49 (94% knockdown relative to reference)

### DESeq2 model

For each gene g, the NB GLM is:

```
Full:    log(μ_gi) = β₀ + β_construct + β_dose + γ_g × prnp_shape_i
Reduced: log(μ_gi) = β₀ + β_construct + β_dose
```

Where:
- `β_construct` = construct intercept (captures baseline expression difference)
- `β_dose` = categorical dose effects (captures shared AAV dose-response)
- `prnp_shape_i` = PRNP's template value at sample i's dose (0 for reference samples)
- `γ_g` = **template coefficient** — the quantity of interest

The LRT tests H₀: γ_g = 0 with **1 degree of freedom**.

### Why 1 df matters

The standard construct×dose interaction test uses 5 df (one per non-reference dose
level). The template test uses 1 df. This buys 4 extra degrees of freedom in power,
which is substantial:

- Standard interaction: 63 genes at FDR < 0.05
- Template test: 302 genes at FDR < 0.05 (4.8× more discoveries)
- All 5 known true positives in top 8 (vs top 8 for interaction)

The power gain comes from the constraint: instead of testing "does this gene
diverge between constructs in *any* pattern?", we test "does it diverge in
*PRNP's specific pattern*?". This is more powerful when the null is false in
the expected direction, and equally valid when the null is true (1-df chi-squared
is still the correct null distribution).

### Interpretation of γ_g

The template coefficient γ_g has a direct biological interpretation:

- **γ = 1.0**: gene follows PRNP's dose-response exactly (same knockdown at every dose)
- **γ = 0.5**: gene has half of PRNP's knockdown at every dose
- **γ = 0.0**: gene is unaffected by CHARM (null)
- **γ < 0**: gene is upregulated by CHARM (opposite direction)

For the known true positives:
- PRNP: γ = 1.00 (by construction)
- CXCL6: γ = 0.43
- CXCL1: γ = 0.40
- IL1B: γ = 0.35
- TFPI2: γ = 0.31

---

## Stage 2: Empirical Bayes Local FDR on Z-scores

### Theoretical basis

Under H₀ (no CHARM effect), the z-score z_g = γ̂_g / SE(γ̂_g) ~ N(0, 1) by
standard GLM asymptotics. This is a **known null distribution** — no permutations
or simulations needed.

The observed z-scores across all genes follow a mixture:

```
f(z) = π₀ × φ(z) + (1 - π₀) × f₁(z)
```

Where:
- π₀ = fraction of true nulls (~0.98 for this dataset)
- φ(z) = N(0,1) density (theoretical null)
- f₁(z) = density of z-scores for true CHARM hits (unknown, estimated empirically)
- f(z) = marginal density (estimated via kernel density on observed z-scores)

### Local FDR

The local false discovery rate at z-score z is:

```
lfdr(z) = π₀ × φ(z) / f(z)
```

This is the posterior probability that a gene with z-score z is a null gene.
Equivalently, 1 - lfdr(z) is the posterior probability of being a true CHARM hit.

**Advantages over BH-FDR:**
- Provides per-gene posterior probabilities (not just reject/accept)
- More powerful in the tails (where f(z) >> φ(z), lfdr → 0 regardless of N)
- Natural "E-value" interpretation: lfdr × N_genes = expected false positives
  if you call this gene significant

**Connection to BLAST E-values:**
BLAST uses E = K × m × n × exp(-λS) where the null follows a Gumbel distribution.
Here, E ≈ N × 2Φ(-|z|) where the null follows N(0,1). Both compute "expected false
positives at this score" from a theoretically known null — no empirical calibration
needed for the null, only for π₀.

### Estimating π₀

Use the central density: π₀ ≈ f(0) / φ(0). Since most genes are null, the
observed density near zero approximates π₀ × φ(0). This is Efron's method.

---

## Stage 3: Hierarchical 3PL on Confirmed Hits

### Motivation

After identifying CHARM hits (lfdr < threshold), fit a parametric sigmoid to
estimate shared CHARM parameters:

- **Population EC50**: the MOI at which CHARM reaches 50% of maximum effect
- **Per-gene emax**: the maximum knockdown for each gene
- **Population Hill = 1**: fixed (3-parameter logistic)

### Model

For confirmed CHARM genes, on reference-normalized data:

```
log2(count_173 / mean_183) ~ offset_g + emax_g × sigmoid(logdose - logec50_g)
sigmoid(x) = 1 / (1 + exp(-x))
```

With hierarchical priors:
- `logec50_g ~ N(μ_ec50, σ_ec50)` — shared EC50 across CHARM genes
- `emax_g ~ N(μ_emax, σ_emax)` — shared effect size distribution

### Why this works now (but not before)

Earlier attempts at hierarchical sigmoid fitting failed because:
1. Hill/EC50 ridge → Laplace singularity (fixed: Hill = 1)
2. AAV contamination → EM collapse (fixed: Stage 1 removes non-CHARM genes)
3. Too many genes in the slab → σ expands (fixed: only confirmed hits)

By restricting to Stage 1/2 confirmed hits (~20-50 genes), the hierarchy has
a clean population to pool from. The EC50 prior is learned from genes that
are genuinely CHARM-like, not contaminated by AAV.

### Fitting

Use `brms` with NB family, or custom IRLS + L-BFGS in Julia:
- IRLS profiles out the linear parameters (intercept, construct, dose effects)
- L-BFGS optimizes the 2 sigmoid parameters (emax, logec50) per gene
- EM or MCMC learns population hyperparameters (μ_ec50, σ_ec50)

---

## Pipeline Summary

```
Raw counts (17,256 genes × 72 samples)
    │
    ├── DESeq2: estimate size factors + dispersions
    │
    ├── Stage 1: PRNP template test (1-df LRT)
    │   └── p-values for "PRNP-like dose-response"
    │
    ├── Stage 2: Empirical Bayes local FDR on z-scores
    │   └── Posterior probabilities of being CHARM
    │   └── E-values: expected false positives at each threshold
    │
    └── Stage 3: Hierarchical 3PL on confirmed hits
        └── Population EC50 estimate
        └── Per-gene emax (CHARM potency)
```

**Key properties:**
- No arbitrary thresholds (FDR/lfdr are data-driven)
- 1-df test is maximally powerful for CHARM-shaped effects
- Theoretical null distribution (no permutations needed)
- Sigmoid shape enforced only on confirmed hits (not used for discovery)
- DESeq2 handles dispersions, size factors, shrinkage (battle-tested)
