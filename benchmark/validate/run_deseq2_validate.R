#!/usr/bin/env Rscript
# DESeq2 dispersion validation harness (parameterized by scenario).
#
# Simulates a count matrix with a known mean-dispersion trend (and, in the "hard"
# scenario, genuine lognormal scatter of per-gene dispersions around the trend so
# the prior-variance / trigamma machinery is actually exercised), runs the full
# DESeq2 dispersion pipeline, and exports EVERY intermediate so the Julia
# (LongTails) port can be checked stage-by-stage.
#
# Usage:
#   Rscript benchmark/validate/run_deseq2_validate.R easy   # 12 samples, no scatter (prior var floors)
#   Rscript benchmark/validate/run_deseq2_validate.R hard   # 24 samples, dispSD=0.7 (prior var unfloored)
#
# Outputs (benchmark/validate/<scenario>/): counts.csv, coldata.csv, model_matrix.csv,
#   size_factors.csv, deseq2_disp.csv, deseq2_scalars.csv

suppressPackageStartupMessages(library(DESeq2))

args <- commandArgs(trailingOnly = TRUE)
scenario <- if (length(args) >= 1) args[1] else "easy"
cfg <- switch(scenario,
  easy = list(n_genes = 3000,  m = 12, dispSD = 0.0, nlevels = 2),
  hard = list(n_genes = 4000,  m = 24, dispSD = 0.7, nlevels = 2),
  # real-data scale: ~38k genes x 72 samples, 12-level design (p=12) to mimic
  # the ~ batch + construct*dose_factor model's parameter count.
  big  = list(n_genes = 38000, m = 72, dispSD = 0.5, nlevels = 12),
  stop("unknown scenario: ", scenario))

outdir <- file.path("benchmark", "validate", scenario)
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

a0_true <- 0.1; a1_true <- 4.0
trend <- function(x) a1_true / x + a0_true

# --- simulate counts directly so we control the dispersion scatter ---------
set.seed(1)
n_genes <- cfg$n_genes; m <- cfg$m; nlev <- cfg$nlevels
condition <- factor(rep(seq_len(nlev), each = m / nlev))
libfac <- rep(c(0.6, 0.8, 1.0, 1.2, 1.5, 2.0), length.out = m)

base_mu  <- 2^rnorm(n_genes, mean = 6, sd = 2)            # per-gene baseline mean
disp_g   <- trend(base_mu) * exp(rnorm(n_genes, 0, cfg$dispSD))  # per-gene dispersion
# per-gene log2 fold-change for each non-reference level (level 1 is reference)
lfc_mat  <- matrix(rnorm(n_genes * (nlev - 1), 0, 1), n_genes, nlev - 1)

mu_mat <- matrix(0, n_genes, m)
for (j in seq_len(m)) {
  lev <- as.integer(condition[j])
  grp_lfc <- if (lev == 1) rep(0, n_genes) else lfc_mat[, lev - 1]
  mu_mat[, j] <- base_mu * 2^grp_lfc * libfac[j]
}
counts <- matrix(rnbinom(n_genes * m, mu = mu_mat, size = 1 / disp_g),
                 nrow = n_genes)
storage.mode(counts) <- "integer"
rownames(counts) <- sprintf("gene%05d", seq_len(n_genes))
colnames(counts) <- sprintf("s%02d", seq_len(m))

dds <- DESeqDataSetFromMatrix(countData = counts,
                              colData = data.frame(condition = condition),
                              design = ~ condition)
keep <- rowSums(counts(dds)) >= 10
dds <- dds[keep, ]
cat(sprintf("[%s] genes after filtering: %d / %d, samples: %d\n",
            scenario, nrow(dds), n_genes, ncol(dds)))

dds <- estimateSizeFactors(dds)
dds <- estimateDispersions(dds, fitType = "parametric")

mm <- model.matrix(design(dds), as.data.frame(colData(dds)))
dispFn <- dispersionFunction(dds)
md <- mcols(dds)
gene_id <- rownames(dds)

write.csv(data.frame(gene_id = gene_id, counts(dds), check.names = FALSE),
          file.path(outdir, "counts.csv"), row.names = FALSE)
write.csv(data.frame(sample = colnames(dds), condition = colData(dds)$condition),
          file.path(outdir, "coldata.csv"), row.names = FALSE)
write.csv(as.data.frame(mm), file.path(outdir, "model_matrix.csv"), row.names = FALSE)
write.csv(data.frame(sample = colnames(dds), size_factor = sizeFactors(dds)),
          file.path(outdir, "size_factors.csv"), row.names = FALSE)
write.csv(data.frame(
  gene_id     = gene_id,
  baseMean    = md$baseMean,
  dispGeneEst = md$dispGeneEst,
  dispFit     = md$dispFit,
  dispMAP     = md$dispMAP,
  dispersion  = md$dispersion,
  dispOutlier = as.integer(md$dispOutlier)
), file.path(outdir, "deseq2_disp.csv"), row.names = FALSE)

coefs <- attr(dispFn, "coefficients")
write.csv(data.frame(
  asymptDisp     = unname(coefs["asymptDisp"]),
  extraPois      = unname(coefs["extraPois"]),
  dispPriorVar   = attr(dispFn, "dispPriorVar"),
  varLogDispEsts = attr(dispFn, "varLogDispEsts"),
  m              = nrow(mm),
  p              = ncol(mm)
), file.path(outdir, "deseq2_scalars.csv"), row.names = FALSE)

cat(sprintf("[%s] a0=%.5f a1=%.4f dispPriorVar=%.4f varLogDispEsts=%.4f (m=%d,p=%d)\n",
            scenario, coefs["asymptDisp"], coefs["extraPois"],
            attr(dispFn, "dispPriorVar"), attr(dispFn, "varLogDispEsts"),
            nrow(mm), ncol(mm)))
