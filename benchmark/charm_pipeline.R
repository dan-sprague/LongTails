#!/usr/bin/env Rscript
# Full CHARM pipeline: PRNP template → empirical Bayes lfdr → hierarchical 3PL
#
# Stage 1: DESeq2 1-df PRNP template LRT
# Stage 2: Empirical Bayes local FDR on z-scores
# Stage 3: Mixed-effects 3PL on confirmed hits (excl. PRNP)

suppressMessages(library(DESeq2))
library(tidyverse)
library(brms)

# ══════════════════════════════════════════════════════════════════════════════
# Load data
# ══════════════════════════════════════════════════════════════════════════════

data_dir <- file.path(dirname(getwd()), "u19_rnaseq", "data")

lut <- read_csv(file.path(data_dir, "20260307_LUTDan_SVG_PMJTDJ (1).csv"),
                show_col_types = FALSE) %>%
  mutate(num = as.integer(gsub("#", "", key))) %>%
  filter(num <= 108) %>%
  extract(Sample,
          into = c("celltype", "construct", "moi_str", "batch", "rep"),
          regex = "^([^_]+)_([^_]+)_([^_]+)_(B\\d+)_(R\\d+)$",
          remove = FALSE) %>%
  mutate(
    MOI = case_when(
      moi_str == "0k" ~ 0,
      moi_str == "0.5k" ~ 500,
      TRUE ~ as.numeric(gsub("k", "", moi_str)) * 1000
    )
  ) %>%
  filter(construct %in% c("PRNP173", "PRNP183"))

expr_raw <- read_tsv(file.path(data_dir, "PMJTDJ_results",
                               "PMJTDJ-expression-matrix.tsv"),
                     show_col_types = FALSE)

count_cols <- grep("_count$", names(expr_raw), value = TRUE)
sample_nums <- as.integer(gsub("PMJTDJ_(\\d+)_count", "\\1", count_cols))
col_map <- setNames(count_cols, as.character(sample_nums))
valid_nums <- intersect(sample_nums, lut$num)
lut_filt <- lut %>% filter(num %in% valid_nums) %>% arrange(num)

count_mat <- as.matrix(expr_raw[, col_map[as.character(lut_filt$num)]])
rownames(count_mat) <- expr_raw$gene_id
colnames(count_mat) <- paste0("S", seq_len(ncol(count_mat)))
storage.mode(count_mat) <- "integer"

gene_display <- setNames(expr_raw$gene_name, expr_raw$gene_id)

# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: PRNP template test
# ══════════════════════════════════════════════════════════════════════════════

cat("── Stage 1: PRNP template test ──\n")

prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
unique_mois <- sort(unique(lut_filt$MOI))

prnp_fc <- numeric(length(unique_mois))
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act_idx <- which(lut_filt$construct == "PRNP173" & lut_filt$MOI == d)
  ref_idx <- which(lut_filt$construct == "PRNP183" & lut_filt$MOI == d)
  prnp_fc[di] <- log2(max(mean(count_mat[prnp_id, act_idx]), 0.5) /
                       max(mean(count_mat[prnp_id, ref_idx]), 0.5))
}

prnp_shape <- numeric(nrow(lut_filt))
for (i in seq_len(nrow(lut_filt))) {
  if (lut_filt$construct[i] == "PRNP173") {
    prnp_shape[i] <- prnp_fc[which(unique_mois == lut_filt$MOI[i])]
  }
}

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  prnp_shape = prnp_shape,
  row.names = colnames(count_mat)
)

dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose + prnp_shape)
keep <- rowSums(counts(dds) >= 10) >= 6
dds <- dds[keep, ]

dds <- DESeq(dds, test = "LRT", reduced = ~ construct + dose, quiet = TRUE)
cat(sprintf("  Genes tested: %d\n", nrow(dds)))

# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: Empirical Bayes local FDR on z-scores
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Stage 2: Empirical Bayes local FDR ──\n")

coef_res <- results(dds, name = "prnp_shape")
z_scores <- coef_res$stat
z_scores[is.na(z_scores)] <- 0
coefs <- coef_res$log2FoldChange
coefs[is.na(coefs)] <- 0

# Estimate π₀ from central density
# Under null, z ~ N(0,1), so density at 0 = φ(0) = 1/√(2π) ≈ 0.3989
# Observed density at 0 ≈ π₀ × φ(0) + (1-π₀) × f₁(0)
# Since f₁(0) is small for real effects, π₀ ≈ f̂(0) / φ(0)
f_obs <- density(z_scores, bw = "SJ", n = 2048)
f_at_zero <- approx(f_obs$x, f_obs$y, xout = 0)$y
pi0 <- min(f_at_zero / dnorm(0), 1)
cat(sprintf("  π₀ estimate: %.4f (%.1f%% null)\n", pi0, pi0 * 100))

# Local FDR: lfdr(z) = π₀ × φ(z) / f(z)
f_null <- dnorm(z_scores)
f_marginal <- approx(f_obs$x, f_obs$y, xout = z_scores, rule = 2)$y
f_marginal <- pmax(f_marginal, 1e-10)

lfdr <- pmin(pi0 * f_null / f_marginal, 1)

# E-values: expected false positives = N × p-value
n_genes <- length(z_scores)
evalues <- n_genes * 2 * pnorm(-abs(z_scores))

cat(sprintf("  lfdr < 0.01: %d\n", sum(lfdr < 0.01)))
cat(sprintf("  lfdr < 0.05: %d\n", sum(lfdr < 0.05)))
cat(sprintf("  lfdr < 0.20: %d\n", sum(lfdr < 0.20)))

# Build results table
res_all <- tibble(
  gene_id = rownames(coef_res),
  gene = ifelse(is.na(gene_display[gene_id]), gene_id, gene_display[gene_id]),
  coef = coefs,
  z = z_scores,
  pvalue = coef_res$pvalue,
  fdr = coef_res$padj,
  lfdr = lfdr,
  evalue = evalues
) %>%
  arrange(pvalue)

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

cat("\n")
cat(strrep("=", 130), "\n")
cat(sprintf("%-5s %-15s %8s %8s %12s %10s %10s %10s %4s\n",
            "Rank", "Gene", "coef", "z", "pvalue", "FDR", "lfdr", "E-value", "TP"))
cat(strrep("-", 130), "\n")

for (i in 1:min(50, nrow(res_all))) {
  r <- res_all[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %8.4f %8.2f %12.2e %10.2e %10.4f %10.2e %4s\n",
              i, r$gene, r$coef, r$z, r$pvalue, r$fdr, r$lfdr, r$evalue, tp))
}

cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- res_all %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  rank <- which(res_all$gene == gene)[1]
  cat(sprintf("  %-10s coef=%.4f z=%.2f lfdr=%.6f E=%.2e rank=%d\n",
              gene, r$coef[1], r$z[1], r$lfdr[1], r$evalue[1], rank))
}

# ══════════════════════════════════════════════════════════════════════════════
# Stage 3: Mixed-effects 3PL on confirmed hits (excluding PRNP)
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Stage 3: Hierarchical 3PL on confirmed hits ──\n")

# Select confirmed CHARM hits: lfdr < 0.05, positive coefficient (PRNP-like direction)
# Exclude PRNP itself since it defines the template
charm_hits <- res_all %>%
  filter(fdr < 0.05, lfdr < 0.05, coef > 0.1, gene != "PRNP") %>%
  pull(gene)

cat(sprintf("Fitting hierarchical 3PL on %d confirmed hits (excl. PRNP)\n",
            length(charm_hits)))

# Build reference-normalized data for PRNP173
lut_173 <- lut_filt %>% filter(construct == "PRNP173")
lut_183 <- lut_filt %>% filter(construct == "PRNP183")
idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")
norm_counts <- counts(dds, normalized = TRUE)

# Get template coefficients for weighting
charm_coefs <- res_all %>%
  filter(gene %in% charm_hits) %>%
  select(gene, coef) %>%
  distinct(gene, .keep_all = TRUE)

data_3pl <- tibble()
for (gene in charm_hits) {
  gid <- res_all %>% filter(gene == !!gene) %>% pull(gene_id) %>% `[`(1)
  if (!(gid %in% rownames(norm_counts))) next

  gene_coef <- charm_coefs %>% filter(gene == !!gene) %>% pull(coef)

  for (i in seq_along(idx_173)) {
    si <- idx_173[i]
    d <- lut_173$MOI[i]
    ref_idx <- idx_183[lut_183$MOI == d]
    ref_mean <- max(mean(norm_counts[gid, ref_idx]), 0.1)
    log_ratio <- log2(max(norm_counts[gid, si], 0.5) / ref_mean)

    data_3pl <- bind_rows(data_3pl, tibble(
      gene = gene,
      logdose = log2(d + 1),
      logratio = log_ratio,
      prnp_weight = gene_coef
    ))
  }
}

data_3pl <- data_3pl %>% mutate(gene = factor(gene))

cat(sprintf("Data: %d observations, %d genes\n",
            nrow(data_3pl), length(unique(data_3pl$gene))))

# Weight summary
w_summary <- data_3pl %>% distinct(gene, prnp_weight) %>% arrange(desc(prnp_weight))
cat(sprintf("Weights (PRNP coef): min=%.3f median=%.3f max=%.3f\n",
            min(w_summary$prnp_weight), median(w_summary$prnp_weight),
            max(w_summary$prnp_weight)))

# brms 3PL: logratio ~ offset + emax * inv_logit(logdose - logecfifty)
# Hierarchy on logecfifty (shared EC50) and emax (shared effect distribution)

# 3PL (Hill=1 fixed), weighted by PRNP template coefficient
formula_3pl <- bf(
  logratio | weights(prnp_weight) ~ offset + emax * inv_logit(logdose - logecfifty),
  offset ~ 1 + (1 | gene),
  emax ~ 1 + (1 | gene),
  logecfifty ~ 1 + (1 | gene),
  nl = TRUE
)

priors <- c(
  prior(normal(0, 0.5), nlpar = "offset"),
  prior(normal(-1.5, 1), nlpar = "emax"),
  prior(normal(13, 2), nlpar = "logecfifty"),
  prior(exponential(2), class = "sd", nlpar = "offset"),
  prior(exponential(1), class = "sd", nlpar = "emax"),
  prior(exponential(1), class = "sd", nlpar = "logecfifty")
)

cat("\nFitting brms hierarchical 3PL (Hill=1)...\n")

fit_3pl <- brm(
  formula_3pl,
  data = data_3pl,
  family = gaussian(),
  prior = priors,
  chains = 4, cores = 4,
  iter = 4000, warmup = 1500,
  seed = 42,
  control = list(adapt_delta = 0.95, max_treedepth = 12),
  silent = 2, refresh = 0
)

cat("\n── Model Summary ──\n")
print(summary(fit_3pl))

# Population-level estimates
fixef_df <- fixef(fit_3pl)
pop_ec50 <- fixef_df["logecfifty_Intercept", "Estimate"]
pop_emax <- fixef_df["emax_Intercept", "Estimate"]
cat(sprintf("\nPopulation EC50: 2^%.2f - 1 = %.0f MOI\n", pop_ec50, 2^pop_ec50 - 1))
cat(sprintf("Population Emax: %.3f (%.1f%% knockdown)\n",
            pop_emax, (1 - 2^pop_emax) * 100))
cat(sprintf("Population Hill: 1 (fixed)\n"))

# Per-gene estimates
ranef_df <- ranef(fit_3pl)
gene_est <- tibble(gene = levels(data_3pl$gene)) %>%
  mutate(
    emax = fixef_df["emax_Intercept", "Estimate"] +
           ranef_df$gene[gene, "Estimate", "emax_Intercept"],
    logec50 = fixef_df["logecfifty_Intercept", "Estimate"] +
              ranef_df$gene[gene, "Estimate", "logecfifty_Intercept"],
    ec50_moi = 2^logec50 - 1,
    pct_kd = (1 - 2^emax) * 100
  ) %>%
  arrange(emax)

cat("\n── Per-gene estimates (shrunk toward population) ──\n")
cat(sprintf("%-15s %8s %8s %10s %8s %4s\n",
            "Gene", "emax", "logEC50", "EC50(MOI)", "pct_kd", "TP"))
cat(strrep("-", 60), "\n")

for (i in 1:nrow(gene_est)) {
  r <- gene_est[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-15s %8.3f %8.2f %10.0f %7.1f%% %4s\n",
              r$gene, r$emax, r$logec50, r$ec50_moi, r$pct_kd, tp))
}

# Hierarchical SDs
cat("\n── Hierarchical SDs ──\n")
print(VarCorr(fit_3pl))

# ── Correlation between weight and fitted parameters ──
cat("\n── Weight vs parameter correlations ──\n")

gene_est <- gene_est %>%
  left_join(charm_coefs, by = "gene")

cat(sprintf("  cor(weight, emax):    %.4f\n", cor(gene_est$coef, gene_est$emax)))
cat(sprintf("  cor(weight, logec50): %.4f\n", cor(gene_est$coef, gene_est$logec50)))
cat(sprintf("  cor(weight, pct_kd):  %.4f\n", cor(gene_est$coef, gene_est$pct_kd)))

# Show scatter: weight vs EC50
cat("\nWeight vs EC50 (top 20 by weight):\n")
cat(sprintf("  %-15s %8s %8s %10s\n", "Gene", "weight", "logEC50", "EC50(MOI)"))
cat(strrep("-", 50), "\n")
top_by_weight <- gene_est %>% arrange(desc(coef)) %>% head(20)
for (i in 1:nrow(top_by_weight)) {
  r <- top_by_weight[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("  %-15s %8.4f %8.2f %10.0f %s\n",
              r$gene, r$coef, r$logec50, r$ec50_moi, tp))
}

cat("\n── Final Summary ──\n")
cat(sprintf("Stage 1: %d genes tested, %d at FDR<0.05\n",
            n_genes, sum(res_all$fdr < 0.05, na.rm = TRUE)))
cat(sprintf("Stage 2: π₀=%.4f, %d at lfdr<0.05\n", pi0, sum(lfdr < 0.05)))
cat(sprintf("Stage 3: %d genes fit, population EC50≈%.0f MOI\n",
            length(charm_hits), 2^pop_ec50 - 1))
