#!/usr/bin/env Rscript
# CHARM detection using 183 as per-gene toxicity control
#
# For each gene: model 173 counts as 183 response (toxicity) + CHARM sigmoid
#
# Model (NB GAM on 173 counts):
#   log(mu_173) = offset(log(sf)) + s_183(logdose) + beta_charm * prnp_template
#
# Where s_183 is that gene's own 183 dose profile (fitted GAM or dose means),
# used as an offset or smooth covariate. beta_charm captures the CHARM-specific
# deviation from the 183 pattern.
#
# Alternatively: model BOTH constructs jointly
#   log(mu) = offset(log(sf)) + s(logdose) + construct:prnp_shape
# where s(logdose) captures shared dose effects and construct:prnp_shape
# captures CHARM-specific effects.

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))
suppressMessages(library(mgcv))
suppressMessages(library(MASS))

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

# Size factors (joint across both constructs)
dds_sf <- DESeqDataSetFromMatrix(count_mat,
  data.frame(x = rep(1, ncol(count_mat)), row.names = colnames(count_mat)), ~ 1)
dds_sf <- estimateSizeFactors(dds_sf)
sf_all <- sizeFactors(dds_sf)

# ══════════════════════════════════════════════════════════════════════════════
# Setup
# ══════════════════════════════════════════════════════════════════════════════

unique_mois <- sort(unique(lut_filt$MOI))
logdoses <- log2(unique_mois + 1)

idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")

# PRNP template: its own 183-normalized dose profile
prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
nc <- counts(dds_sf, normalized = TRUE)

prnp_fc <- numeric(length(unique_mois))
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act <- nc[prnp_id, idx_173[lut_filt$MOI[idx_173] == d]]
  ref <- nc[prnp_id, idx_183[lut_filt$MOI[idx_183] == d]]
  prnp_fc[di] <- log2(max(mean(act), 0.5) / max(mean(ref), 0.5))
}
cat(sprintf("PRNP FC template: %s\n", paste(sprintf("%.3f", prnp_fc), collapse = ", ")))

# ══════════════════════════════════════════════════════════════════════════════
# Per-gene test: joint model on BOTH constructs
#
# For all 72 samples (both constructs):
#   Full:    log(mu) ~ s(logdose, by=construct) + prnp_shape
#   Reduced: log(mu) ~ s(logdose, by=construct)
#
# The s(logdose, by=construct) fits a SEPARATE smooth per construct,
# absorbing ALL dose effects including toxicity in each construct.
# prnp_shape tests for ADDITIONAL CHARM-specific deviation beyond
# what the per-construct smooths explain.
#
# This is the key: the 183 smooth absorbs toxicity. The 173 smooth
# absorbs toxicity + CHARM. The prnp_shape term asks: is there a
# PRNP-shaped component in the 173-vs-183 difference?
# ══════════════════════════════════════════════════════════════════════════════

# Build sample-level data frame
sample_df <- tibble(
  sample_idx = 1:ncol(count_mat),
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  is_active = as.numeric(construct == "PRNP173"),
  MOI = lut_filt$MOI,
  logdose = log2(lut_filt$MOI + 1),
  log_sf = log(sf_all),
  prnp_shape = 0
)
# Set PRNP template for active samples
for (i in seq_len(nrow(sample_df))) {
  if (sample_df$is_active[i] == 1) {
    di <- which(unique_mois == sample_df$MOI[i])
    sample_df$prnp_shape[i] <- prnp_fc[di]
  }
}

# Filter genes
keep <- rowSums(count_mat >= 10) >= 6
gene_ids <- rownames(count_mat)[keep]
n_genes <- length(gene_ids)
cat(sprintf("Testing %d genes\n\n", n_genes))

# ══════════════════════════════════════════════════════════════════════════════
# Fit per gene
# ══════════════════════════════════════════════════════════════════════════════

results <- tibble()
t0 <- proc.time()["elapsed"]

for (gi in seq_len(n_genes)) {
  gid <- gene_ids[gi]
  gname <- gene_display[gid]

  df <- sample_df %>% mutate(y = count_mat[gid, ])

  # Skip very low counts
  if (max(df$y) < 5) next

  # Full model: per-construct smooth + PRNP template
  # The by=construct gives each construct its own smooth
  fit_full <- tryCatch(
    gam(y ~ s(logdose, by = construct, k = 5, bs = "tp") + prnp_shape,
        family = nb(), offset = log_sf, data = df, method = "REML"),
    error = function(e) NULL)

  # Reduced: per-construct smooth only (no PRNP template)
  fit_reduced <- tryCatch(
    gam(y ~ s(logdose, by = construct, k = 5, bs = "tp"),
        family = nb(), offset = log_sf, data = df, method = "REML"),
    error = function(e) NULL)

  if (is.null(fit_full) || is.null(fit_reduced)) next

  # LRT: does adding prnp_shape improve the fit?
  dev_diff <- max(deviance(fit_reduced) - deviance(fit_full), 0)
  pval <- pchisq(dev_diff, df = 1, lower.tail = FALSE)

  # PRNP template coefficient
  beta <- coef(fit_full)["prnp_shape"]

  # Also extract the 173 and 183 smooth edf for diagnostics
  edf_summary <- summary(fit_full)
  edf_173 <- edf_summary$s.table[grep("PRNP173", rownames(edf_summary$s.table)), "edf"]
  edf_183 <- edf_summary$s.table[grep("PRNP183", rownames(edf_summary$s.table)), "edf"]

  results <- bind_rows(results, tibble(
    gene_id = gid,
    gene = gname,
    beta = beta,
    pval = pval,
    dev_diff = dev_diff,
    edf_173 = edf_173,
    edf_183 = edf_183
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
  mutate(fdr = p.adjust(pval, method = "BH")) %>%
  arrange(pval)

n_sig <- sum(results$fdr < 0.05, na.rm = TRUE)
n_knockdown <- sum(results$fdr < 0.05 & results$beta > 0, na.rm = TRUE)
n_up <- sum(results$fdr < 0.05 & results$beta < 0, na.rm = TRUE)

cat(sprintf("\nFDR < 0.05: %d\n", n_sig))
cat(sprintf("  Knockdown (beta > 0): %d\n", n_knockdown))
cat(sprintf("  Upregulation (beta < 0): %d\n", n_up))

# Display top hits
cat(sprintf("\n%s\n", strrep("=", 120)))
cat(sprintf("%-5s %-15s %8s %12s %10s %8s %8s %4s\n",
            "Rank", "Gene", "beta", "pvalue", "FDR", "edf_173", "edf_183", "TP"))
cat(strrep("-", 120), "\n")

# Knockdown hits
knockdown <- results %>% filter(beta > 0) %>% arrange(pval) %>% head(50)
for (i in 1:nrow(knockdown)) {
  r <- knockdown[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %8.4f %12.2e %10.2e %8.2f %8.2f %4s\n",
              i, r$gene, r$beta, r$pval, r$fdr, r$edf_173, r$edf_183, tp))
}

cat(sprintf("\n%s\n", strrep("=", 120)))
cat("UPREGULATION\n")
upreg <- results %>% filter(beta < 0) %>% arrange(pval) %>% head(20)
for (i in 1:nrow(upreg)) {
  r <- upreg[i, ]
  cat(sprintf("%-5d %-15s %8.4f %12.2e %10.2e %8.2f %8.2f\n",
              i, r$gene, r$beta, r$pval, r$fdr, r$edf_173, r$edf_183))
}

cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- results %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  rank <- which(knockdown$gene == gene)
  cat(sprintf("  %-10s  beta=%.4f  FDR=%.2e  edf_173=%.2f  edf_183=%.2f  rank=%s\n",
              gene, r$beta[1], r$fdr[1], r$edf_173[1], r$edf_183[1],
              ifelse(length(rank) > 0, as.character(rank), "not in top 50")))
}
