#!/usr/bin/env Rscript
# Two-signal model: CHARM + toxicity as separate covariates
#
# 1. Learn toxicity shape from PRNP183 (PC1 of 183 dose profiles)
# 2. For each gene, NB GLM on 173 counts:
#      log(mu) = offset(log_sf) + intercept + beta_tox * tox_shape + beta_charm * prnp_shape
# 3. Test beta_charm ≠ 0 controlling for beta_tox
#
# The tox_shape is the same for all genes (shared kinetics, different magnitude).
# prnp_shape is the PRNP template (shared shape, different magnitude).

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))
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

# Size factors
dds_sf <- DESeqDataSetFromMatrix(count_mat,
  data.frame(x = rep(1, ncol(count_mat)), row.names = colnames(count_mat)), ~ 1)
dds_sf <- estimateSizeFactors(dds_sf)
sf_all <- sizeFactors(dds_sf)
nc <- counts(dds_sf, normalized = TRUE)

unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)
idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")

# ══════════════════════════════════════════════════════════════════════════════
# Step 1: Learn toxicity shape from PRNP183
# ══════════════════════════════════════════════════════════════════════════════

cat("── Learning toxicity shape from PRNP183 ──\n")

# Compute dose-level means in 183 for all expressed genes (log2 scale)
keep <- rowSums(count_mat >= 10) >= 6
gene_ids_all <- rownames(count_mat)[keep]
n_genes <- length(gene_ids_all)

# Matrix of 183 dose profiles: n_genes x n_doses (log2 normalized counts)
profile_183 <- matrix(0, nrow = n_genes, ncol = n_doses)
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  samps <- idx_183[lut_filt$MOI[idx_183] == d]
  for (gi in seq_len(n_genes)) {
    profile_183[gi, di] <- log2(max(mean(nc[gene_ids_all[gi], samps]), 0.5))
  }
}

# Center each gene (subtract its mean across doses)
profile_183_centered <- profile_183 - rowMeans(profile_183)

# SVD: PC1 = dominant dose-response pattern in 183
svd_183 <- svd(profile_183_centered)
tox_shape_raw <- svd_183$v[, 1]  # first right singular vector (dose pattern)

# Orient so that positive = increasing with dose (most tox genes go up at high dose)
if (tox_shape_raw[n_doses] < tox_shape_raw[1]) tox_shape_raw <- -tox_shape_raw

# Normalize to unit norm
tox_shape <- tox_shape_raw / sqrt(sum(tox_shape_raw^2))

cat(sprintf("Tox shape (PC1, %.1f%% var): %s\n",
            svd_183$d[1]^2 / sum(svd_183$d^2) * 100,
            paste(sprintf("%.3f", tox_shape), collapse = ", ")))

# Also get PC2 for context
tox_shape2_raw <- svd_183$v[, 2]
if (tox_shape2_raw[n_doses] < tox_shape2_raw[1]) tox_shape2_raw <- -tox_shape2_raw
cat(sprintf("PC2 shape (%.1f%% var): %s\n",
            svd_183$d[2]^2 / sum(svd_183$d^2) * 100,
            paste(sprintf("%.3f", tox_shape2_raw / sqrt(sum(tox_shape2_raw^2))), collapse = ", ")))

# ══════════════════════════════════════════════════════════════════════════════
# Step 2: PRNP template (same as before)
# ══════════════════════════════════════════════════════════════════════════════

prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
prnp_fc <- numeric(n_doses)
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act <- nc[prnp_id, idx_173[lut_filt$MOI[idx_173] == d]]
  ref <- nc[prnp_id, idx_183[lut_filt$MOI[idx_183] == d]]
  prnp_fc[di] <- log2(max(mean(act), 0.5) / max(mean(ref), 0.5))
}
prnp_shape <- prnp_fc / sqrt(sum(prnp_fc^2))  # normalize

cat(sprintf("PRNP shape (normalized): %s\n", paste(sprintf("%.3f", prnp_shape), collapse = ", ")))
cat(sprintf("Correlation(PRNP, tox): %.3f\n", cor(prnp_shape, tox_shape)))

# ══════════════════════════════════════════════════════════════════════════════
# Step 3: DESeq2 with both covariates on ALL samples (both constructs)
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Fitting two-signal model ──\n")

# Build covariates: for active construct samples only, 0 for reference
charm_covar <- numeric(nrow(lut_filt))
tox_covar <- numeric(nrow(lut_filt))

for (i in seq_len(nrow(lut_filt))) {
  di <- which(unique_mois == lut_filt$MOI[i])
  if (lut_filt$construct[i] == "PRNP173") {
    charm_covar[i] <- prnp_shape[di]
    tox_covar[i] <- tox_shape[di]
  }
  # 0 for PRNP183 samples (reference)
}

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  charm = charm_covar,
  tox = tox_covar,
  row.names = colnames(count_mat)
)

# Full: ~ construct + dose + tox + charm
# Reduced: ~ construct + dose + tox (drop charm)
# This tests: is there a CHARM signal after controlling for toxicity?

dds_full <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose + tox + charm)
dds_full <- dds_full[keep, ]
dds_full <- DESeq(dds_full, test = "LRT", reduced = ~ construct + dose + tox, quiet = TRUE)
res_charm <- results(dds_full, name = "charm")

# Also test tox controlling for charm
dds_tox <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose + charm + tox)
dds_tox <- dds_tox[keep, ]
dds_tox <- DESeq(dds_tox, test = "LRT", reduced = ~ construct + dose + charm, quiet = TRUE)
res_tox <- results(dds_tox, name = "tox")

# Shrink
shrunk_charm <- lfcShrink(dds_full, coef = "charm", type = "ashr", quiet = TRUE)
shrunk_tox <- lfcShrink(dds_tox, coef = "tox", type = "ashr", quiet = TRUE)

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

results <- tibble(
  gene_id = rownames(res_charm),
  gene = gene_display[rownames(res_charm)],
  charm_lfc = shrunk_charm$log2FoldChange,
  charm_pval = res_charm$pvalue,
  charm_fdr = res_charm$padj,
  tox_lfc = shrunk_tox$log2FoldChange,
  tox_pval = res_tox$pvalue,
  tox_fdr = res_tox$padj
) %>%
  arrange(charm_pval)

n_charm <- sum(results$charm_fdr < 0.05 & results$charm_lfc > 0, na.rm = TRUE)
n_tox <- sum(results$tox_fdr < 0.05, na.rm = TRUE)
n_both <- sum(results$charm_fdr < 0.05 & results$charm_lfc > 0 &
              results$tox_fdr < 0.05, na.rm = TRUE)

cat(sprintf("\nCHARM significant (FDR<0.05, lfc>0): %d\n", n_charm))
cat(sprintf("Tox significant (FDR<0.05):          %d\n", n_tox))
cat(sprintf("Both significant:                    %d\n", n_both))

cat(sprintf("\n%s\n", strrep("=", 130)))
cat(sprintf("%-5s %-15s %8s %10s %8s %10s %4s\n",
            "Rank", "Gene", "charm_lfc", "charm_FDR", "tox_lfc", "tox_FDR", "TP"))
cat(strrep("-", 130), "\n")

top <- results %>% filter(charm_lfc > 0 | gene %in% TPS) %>% arrange(charm_pval) %>% head(50)
for (i in 1:nrow(top)) {
  r <- top[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %8.4f %10.2e %8.4f %10.2e %4s\n",
              i, r$gene, r$charm_lfc, r$charm_fdr, r$tox_lfc, r$tox_fdr, tp))
}

cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- results %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  cat(sprintf("  %-10s  charm: lfc=%.4f FDR=%.2e  |  tox: lfc=%.4f FDR=%.2e\n",
              gene, r$charm_lfc[1], r$charm_fdr[1], r$tox_lfc[1], r$tox_fdr[1]))
}

# Genes significant for tox but NOT charm (toxicity-only)
tox_only <- results %>%
  filter(tox_fdr < 0.05, (charm_fdr >= 0.05 | charm_lfc <= 0 | is.na(charm_fdr))) %>%
  arrange(tox_pval)

cat(sprintf("\nToxicity-only genes (tox sig, charm not sig): %d\n", nrow(tox_only)))
if (nrow(tox_only) > 0) {
  cat(sprintf("%-5s %-15s %8s %10s %8s %10s\n",
              "Rank", "Gene", "tox_lfc", "tox_FDR", "charm_lfc", "charm_FDR"))
  for (i in 1:min(20, nrow(tox_only))) {
    r <- tox_only[i, ]
    cat(sprintf("%-5d %-15s %8.4f %10.2e %8.4f %10.2e\n",
                i, r$gene, r$tox_lfc, r$tox_fdr, r$charm_lfc, r$charm_fdr))
  }
}
