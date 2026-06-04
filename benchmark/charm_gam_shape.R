#!/usr/bin/env Rscript
# GAM shape test: fit PRNP's smooth, then for each gene test whether
# a free GAM fits significantly better than PRNP's shape (scaled).
#
# Constrained: y_g = α + β * f_PRNP(dose)    (2 params, PRNP shape)
# Free:        y_g = s(dose)                   (~3-4 edf, free shape)
#
# If free >> constrained: gene doesn't match PRNP shape (toxicity?)
# If free ≈ constrained: gene matches PRNP shape (CHARM off-target)

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))
suppressMessages(library(mgcv))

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
TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

# Size factors
dds <- DESeqDataSetFromMatrix(count_mat,
  data.frame(x = rep(1, ncol(count_mat)), row.names = colnames(count_mat)),
  ~ 1)
dds <- estimateSizeFactors(dds)
nc <- counts(dds, normalized = TRUE)

# ══════════════════════════════════════════════════════════════════════════════
# Compute reference-normalized dose profiles (replicate-level)
# ══════════════════════════════════════════════════════════════════════════════

unique_mois <- sort(unique(lut_filt$MOI))
logdoses <- log2(unique_mois + 1)

idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")
lut_173 <- lut_filt[idx_173, ]
lut_183 <- lut_filt[idx_183, ]

# For each gene: reference-normalized fraction at each replicate in active construct
# frac_ij = (active count_ij / sf_i) / (mean ref count at dose_j / mean sf_ref_j)
build_replicate_data <- function(gene_id) {
  baseline_act <- mean(nc[gene_id, idx_173[lut_173$MOI == 0]])
  baseline_ref <- mean(nc[gene_id, idx_183[lut_183$MOI == 0]])
  baseline_ratio <- max(baseline_act / max(baseline_ref, 0.5), 1e-6)

  tibble(
    logdose = log2(lut_173$MOI + 1),
    dose = lut_173$MOI,
    frac = sapply(seq_along(idx_173), function(i) {
      si <- idx_173[i]
      d <- lut_173$MOI[i]
      ref_at_d <- idx_183[lut_183$MOI == d]
      ref_mean <- max(mean(nc[gene_id, ref_at_d]), 0.5)
      (nc[gene_id, si] / ref_mean) / baseline_ratio
    })
  )
}

# ══════════════════════════════════════════════════════════════════════════════
# Fit PRNP GAM on replicate-level data
# ══════════════════════════════════════════════════════════════════════════════

prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
prnp_data <- build_replicate_data(prnp_id)

# GAM with thin plate spline, k=5 (max complexity for 6 unique doses)
prnp_gam <- gam(frac ~ s(logdose, k = 5, bs = "tp"), data = prnp_data)

cat(sprintf("PRNP GAM: edf=%.2f, deviance explained=%.1f%%\n",
            sum(prnp_gam$edf), summary(prnp_gam)$dev.expl * 100))

# PRNP's fitted smooth at the dose levels
prnp_smooth <- predict(prnp_gam, newdata = data.frame(logdose = logdoses))
cat(sprintf("PRNP smooth at doses: %s\n",
            paste(sprintf("%.3f", prnp_smooth), collapse = ", ")))

# ══════════════════════════════════════════════════════════════════════════════
# For each gene: constrained (PRNP shape) vs free (own GAM)
# ══════════════════════════════════════════════════════════════════════════════

# Filter to expressed genes
keep <- rowSums(counts(dds) >= 10) >= 6
gene_ids <- rownames(nc)[keep]
n_genes <- length(gene_ids)
cat(sprintf("\nTesting %d genes\n", n_genes))

results <- tibble()
t0 <- proc.time()["elapsed"]

for (gi in seq_len(n_genes)) {
  gid <- gene_ids[gi]
  gname <- gene_display[gid]

  gene_data <- build_replicate_data(gid)

  # Add PRNP smooth values as a covariate
  gene_data$prnp_smooth <- predict(prnp_gam, newdata = data.frame(logdose = gene_data$logdose))

  # Constrained: frac ~ α + β * prnp_smooth (PRNP shape, 2 params)
  fit_constrained <- tryCatch(
    lm(frac ~ prnp_smooth, data = gene_data),
    error = function(e) NULL)

  # Free: frac ~ s(logdose) (own shape, ~3-4 edf)
  fit_free <- tryCatch(
    gam(frac ~ s(logdose, k = 5, bs = "tp"), data = gene_data),
    error = function(e) NULL)

  if (is.null(fit_constrained) || is.null(fit_free)) next

  rss_constrained <- sum(residuals(fit_constrained)^2)
  rss_free <- sum(residuals(fit_free)^2)
  edf_free <- sum(fit_free$edf)

  # F-test: does the free GAM fit significantly better?
  # df_extra = edf_free - 2 (constrained has 2 params: intercept + slope)
  df_extra <- max(edf_free - 2, 0.1)
  n_obs <- nrow(gene_data)
  df_resid <- n_obs - edf_free - 1

  # F = ((RSS_constrained - RSS_free) / df_extra) / (RSS_free / df_resid)
  f_stat <- ((rss_constrained - rss_free) / df_extra) / (rss_free / max(df_resid, 1))
  f_stat <- max(f_stat, 0)
  shape_pval <- pf(f_stat, df_extra, df_resid, lower.tail = FALSE)

  # Also get the template coefficient (β) and its p-value
  beta <- coef(fit_constrained)["prnp_smooth"]
  beta_pval <- summary(fit_constrained)$coefficients["prnp_smooth", "Pr(>|t|)"]

  # NLS sigmoid for EC50 estimate
  dose_means <- gene_data %>%
    group_by(logdose) %>%
    summarise(frac = mean(frac), .groups = "drop")

  ec50_est <- tryCatch({
    nls_fit <- nls(frac ~ 1 + emax / (1 + exp(-(logdose - logec50))),
                   data = dose_means,
                   start = list(emax = min(dose_means$frac) - 1, logec50 = 12),
                   control = nls.control(maxiter = 200, warnOnly = TRUE))
    coef(nls_fit)["logec50"]
  }, error = function(e) NA)

  results <- bind_rows(results, tibble(
    gene_id = gid,
    gene = gname,
    beta = beta,
    beta_pval = beta_pval,
    rss_constrained = rss_constrained,
    rss_free = rss_free,
    edf_free = edf_free,
    shape_f = f_stat,
    shape_pval = shape_pval,
    logec50 = ec50_est,
    ec50_moi = ifelse(is.na(ec50_est), NA, 2^ec50_est - 1)
  ))

  if (gi %% 2000 == 0) {
    elapsed <- proc.time()["elapsed"] - t0
    cat(sprintf("  [%d/%d] %.0fs\n", gi, n_genes, elapsed))
  }
}

elapsed <- proc.time()["elapsed"] - t0
cat(sprintf("Done in %.0fs\n", elapsed))

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

results <- results %>%
  mutate(
    beta_fdr = p.adjust(beta_pval, method = "BH"),
    shape_fdr = p.adjust(shape_pval, method = "BH")
  ) %>%
  arrange(beta_pval)

# Classification:
#   CHARM: significant template (beta_fdr < 0.05, beta > 0) AND shape consistent (shape_fdr >= 0.05)
#   Toxicity: significant template BUT shape deviates (shape_fdr < 0.05)
#   Or: significant template AND EC50 < 32k

n_sig <- sum(results$beta_fdr < 0.05 & results$beta > 0, na.rm = TRUE)
n_shape_ok <- sum(results$beta_fdr < 0.05 & results$beta > 0 & results$shape_fdr >= 0.05, na.rm = TRUE)
n_shape_bad <- sum(results$beta_fdr < 0.05 & results$beta > 0 & results$shape_fdr < 0.05, na.rm = TRUE)

cat(sprintf("\nTemplate significant (beta>0, FDR<0.05): %d\n", n_sig))
cat(sprintf("  Shape consistent (GAM ≈ PRNP):         %d\n", n_shape_ok))
cat(sprintf("  Shape deviates (GAM ≠ PRNP):           %d\n", n_shape_bad))

# EC50-based classification
n_low_ec50 <- sum(results$beta_fdr < 0.05 & results$beta > 0 & !is.na(results$ec50_moi) & results$ec50_moi < 32000, na.rm = TRUE)
n_high_ec50 <- sum(results$beta_fdr < 0.05 & results$beta > 0 & !is.na(results$ec50_moi) & results$ec50_moi >= 32000, na.rm = TRUE)
cat(sprintf("  EC50 < 32k (CHARM-like):               %d\n", n_low_ec50))
cat(sprintf("  EC50 >= 32k (late onset):               %d\n", n_high_ec50))

cat(sprintf("\n%s\n", strrep("=", 140)))
cat(sprintf("%-5s %-15s %8s %10s %10s %8s %10s %10s %10s %4s\n",
            "Rank", "Gene", "beta", "beta_FDR", "shape_FDR", "edf_free",
            "EC50_MOI", "RSS_prnp", "RSS_free", "TP"))
cat(strrep("-", 140), "\n")

top <- results %>%
  filter(beta > 0) %>%
  arrange(beta_pval) %>%
  head(60)

for (i in 1:nrow(top)) {
  r <- top[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %8.4f %10.2e %10.2e %8.2f %10.0f %10.2f %10.2f %4s\n",
              i, r$gene, r$beta, r$beta_fdr, r$shape_fdr, r$edf_free,
              ifelse(is.na(r$ec50_moi), -1, r$ec50_moi),
              r$rss_constrained, r$rss_free, tp))
}

cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- results %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  cat(sprintf("  %-10s  beta=%.4f  beta_FDR=%.2e  shape_FDR=%.2e  EC50=%.0f MOI  shape=%s\n",
              gene, r$beta[1], r$beta_fdr[1], r$shape_fdr[1],
              ifelse(is.na(r$ec50_moi[1]), -1, r$ec50_moi[1]),
              ifelse(r$shape_fdr[1] >= 0.05, "PRNP-like", "DEVIATES")))
}
