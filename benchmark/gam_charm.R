#!/usr/bin/env Rscript
# GAM-based CHARM detection: fit NB GAM per gene with spline per construct,
# test for condition differences (PRNP173 vs PRNP183).
#
# For each gene:
#   log(E[count]) = s(log_dose, by=construct) + construct + offset(log_sf)
#   NB family with theta estimated per gene
#
# conditionTest: does the 173 curve diverge from the 183 curve?
# Genes ranked by FDR-adjusted p-value.

library(mgcv)
library(tidyverse)

# ── Load data ─────────────────────────────────────────────────────────────────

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
      moi_str == "0k"   ~ 0,
      moi_str == "0.5k" ~ 500,
      TRUE ~ as.numeric(gsub("k", "", moi_str)) * 1000
    ),
    log_dose = log2(MOI + 1)
  ) %>%
  filter(construct %in% c("PRNP173", "PRNP183"))

expr_raw <- read_tsv(file.path(data_dir, "PMJTDJ_results",
                               "PMJTDJ-expression-matrix.tsv"),
                     show_col_types = FALSE)

# Build sample mapping
count_cols <- grep("_count$", names(expr_raw), value = TRUE)
sample_nums <- as.integer(gsub("PMJTDJ_(\\d+)_count", "\\1", count_cols))
col_map <- setNames(count_cols, as.character(sample_nums))

# Filter to samples in LUT
valid_nums <- intersect(sample_nums, lut$num)
lut_filt <- lut %>% filter(num %in% valid_nums) %>% arrange(num)

cat(sprintf("Samples: %d (%d PRNP173, %d PRNP183)\n",
            nrow(lut_filt),
            sum(lut_filt$construct == "PRNP173"),
            sum(lut_filt$construct == "PRNP183")))

# Size factors (median of ratios)
count_mat <- as.matrix(expr_raw[, col_map[as.character(lut_filt$num)]])
rownames(count_mat) <- expr_raw$gene_name
geo_means <- exp(rowMeans(log(count_mat + 1)))
ratios <- sweep(count_mat + 1, 1, geo_means, "/")
sf <- apply(ratios, 2, median)
sf <- sf / exp(mean(log(sf)))
log_sf <- log(sf)

# Filter genes: mean count >= 10 at dose=0 in PRNP173
ctrl_samples <- which(lut_filt$construct == "PRNP173" & lut_filt$MOI == 0)
ctrl_means <- rowMeans(count_mat[, ctrl_samples])
keep_genes <- which(ctrl_means >= 10)
cat(sprintf("Genes passing filter: %d / %d\n", length(keep_genes), nrow(expr_raw)))

# ── Fit GAMs ──────────────────────────────────────────────────────────────────

# Design for all samples
design <- lut_filt %>%
  mutate(
    construct_f = factor(construct, levels = c("PRNP183", "PRNP173")),
    log_sf = log_sf,
    sample_idx = row_number()
  )

# Known true positives
TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

cat(sprintf("\nFitting GAMs for %d genes...\n", length(keep_genes)))

results <- tibble(
  gene = character(),
  pval = numeric(),
  edf = numeric(),         # effective degrees of freedom
  dev_expl = numeric(),    # deviance explained
  theta = numeric(),       # NB dispersion
  mean_173_lo = numeric(), # predicted mean at dose 0 for 173
  mean_173_hi = numeric(), # predicted mean at max dose for 173
  mean_183_lo = numeric(),
  mean_183_hi = numeric()
)

# Process in chunks for progress reporting
n_genes <- length(keep_genes)
chunk_size <- 500
n_chunks <- ceiling(n_genes / chunk_size)

for (chunk in 1:n_chunks) {
  idx_start <- (chunk - 1) * chunk_size + 1
  idx_end <- min(chunk * chunk_size, n_genes)

  if (chunk %% 5 == 1 || chunk == n_chunks) {
    cat(sprintf("  Processing genes %d-%d / %d...\n", idx_start, idx_end, n_genes))
  }

  chunk_results <- list()

  for (gi in idx_start:idx_end) {
    j <- keep_genes[gi]
    gene_name <- expr_raw$gene_name[j]

    d <- design %>%
      mutate(count = as.numeric(count_mat[j, sample_idx]))

    # Skip if all zeros or near-zero
    if (max(d$count) < 5) next

    tryCatch({
      # Full model: separate smooth per construct
      fit_full <- gam(
        count ~ construct_f + s(log_dose, by = construct_f, k = 5, bs = "cr") +
                offset(log_sf),
        family = nb(),
        data = d,
        method = "REML"
      )

      # Reduced model: shared smooth (no condition effect)
      fit_null <- gam(
        count ~ s(log_dose, k = 5, bs = "cr") + offset(log_sf),
        family = nb(),
        data = d,
        method = "REML"
      )

      # Likelihood ratio test
      ll_full <- logLik(fit_full)
      ll_null <- logLik(fit_null)
      dev_diff <- 2 * (as.numeric(ll_full) - as.numeric(ll_null))
      df_diff <- max(attr(ll_full, "df") - attr(ll_null, "df"), 1)
      pval <- pchisq(dev_diff, df = df_diff, lower.tail = FALSE)

      # Predictions at extremes
      nd_lo <- tibble(log_dose = 0, log_sf = 0,
                      construct_f = factor(c("PRNP173", "PRNP183"),
                                          levels = c("PRNP183", "PRNP173")))
      nd_hi <- tibble(log_dose = log2(128001), log_sf = 0,
                      construct_f = factor(c("PRNP173", "PRNP183"),
                                          levels = c("PRNP183", "PRNP173")))

      pred_lo <- predict(fit_full, newdata = nd_lo, type = "response")
      pred_hi <- predict(fit_full, newdata = nd_hi, type = "response")

      chunk_results[[length(chunk_results) + 1]] <- tibble(
        gene = gene_name,
        pval = pval,
        edf = sum(fit_full$edf),
        dev_expl = summary(fit_full)$dev.expl,
        theta = fit_full$family$getTheta(TRUE),
        mean_173_lo = pred_lo[1],
        mean_173_hi = pred_hi[1],
        mean_183_lo = pred_lo[2],
        mean_183_hi = pred_hi[2]
      )
    }, error = function(e) {
      # Skip failed fits
    })
  }

  if (length(chunk_results) > 0) {
    results <- bind_rows(results, bind_rows(chunk_results))
  }
}

# ── Results ───────────────────────────────────────────────────────────────────

results <- results %>%
  mutate(
    fdr = p.adjust(pval, method = "BH"),
    fc_173 = mean_173_hi / mean_173_lo,  # fold change in 173 (high/low dose)
    fc_183 = mean_183_hi / mean_183_lo,  # fold change in 183
    fc_divergence = fc_173 / fc_183       # relative divergence
  ) %>%
  arrange(pval)

cat(sprintf("\nSuccessfully fit: %d genes\n", nrow(results)))
cat(sprintf("FDR < 0.05: %d\n", sum(results$fdr < 0.05)))
cat(sprintf("FDR < 0.01: %d\n", sum(results$fdr < 0.01)))

# Top hits where 173 goes DOWN more than 183 (CHARM-like)
charm_like <- results %>%
  filter(fc_divergence < 1) %>%  # 173 drops relative to 183
  arrange(pval)

cat(sprintf("\nCondition-divergent genes (173 down vs 183): %d\n", nrow(charm_like)))
cat(sprintf("  of which FDR < 0.05: %d\n", sum(charm_like$fdr < 0.05)))

cat("\n")
cat(strrep("=", 120), "\n")
cat("TOP CHARM-LIKE HITS (173 diverges downward from 183)\n")
cat(sprintf("%-5s %-15s %10s %10s %8s %8s %8s %8s %4s\n",
            "Rank", "Gene", "pval", "FDR", "fc_173", "fc_183", "diverg", "dev_expl", "TP"))
cat(strrep("-", 120), "\n")

for (i in 1:min(50, nrow(charm_like))) {
  r <- charm_like[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %10.2e %10.2e %8.3f %8.3f %8.3f %8.3f %4s\n",
              i, r$gene, r$pval, r$fdr, r$fc_173, r$fc_183,
              r$fc_divergence, r$dev_expl, tp))
}

cat("\n")
cat(strrep("=", 60), "\n")
cat("KNOWN TRUE POSITIVES\n")
for (gene in TPS) {
  r <- results %>% filter(gene == !!gene)
  if (nrow(r) == 0) {
    cat(sprintf("  %-10s  NOT FOUND\n", gene))
    next
  }
  charm_rank <- which(charm_like$gene == gene)
  rank_str <- if (length(charm_rank) > 0) sprintf("%d/%d", charm_rank[1], nrow(charm_like)) else "not charm-like"
  overall_rank <- which(results$gene == gene)[1]

  cat(sprintf("  %-10s  pval=%.2e  FDR=%.4f  fc173=%.3f  fc183=%.3f  div=%.3f  rank=%s (overall %d/%d)\n",
              gene, r$pval[1], r$fdr[1], r$fc_173[1], r$fc_183[1],
              r$fc_divergence[1], rank_str, overall_rank, nrow(results)))
}

cat("\nDone!\n")
