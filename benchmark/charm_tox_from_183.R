#!/usr/bin/env Rscript
# Learn toxicity shape from 183: DESeq2 Wald test 128k vs 0k
# Then extract the dose profile of significant genes to build a toxicity template.

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))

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
# DESeq2 Wald test in 183: 128k vs 0k
# ══════════════════════════════════════════════════════════════════════════════

cat("── DESeq2 Wald test: 183 only, 128k vs 0k ──\n")

idx_183 <- which(lut_filt$construct == "PRNP183" & lut_filt$MOI %in% c(0, 128000))
lut_183 <- lut_filt[idx_183, ]

count_183 <- count_mat[, idx_183]
colnames(count_183) <- paste0("R", seq_len(ncol(count_183)))

col_data_183 <- data.frame(
  dose = factor(lut_183$MOI, levels = c("0", "128000")),
  row.names = colnames(count_183)
)

cat(sprintf("  Samples: %d (0k: %d, 128k: %d)\n",
            ncol(count_183),
            sum(lut_183$MOI == 0),
            sum(lut_183$MOI == 128000)))

dds_183 <- DESeqDataSetFromMatrix(count_183, col_data_183, ~ dose)
keep <- rowSums(counts(dds_183) >= 10) >= 3
dds_183 <- dds_183[keep, ]
dds_183 <- DESeq(dds_183, quiet = TRUE)
res_183 <- results(dds_183, contrast = c("dose", "128000", "0"))

cat(sprintf("  Genes tested: %d\n", nrow(res_183)))
cat(sprintf("  FDR < 0.05: %d\n", sum(res_183$padj < 0.05, na.rm = TRUE)))
cat(sprintf("  FDR < 0.01: %d\n", sum(res_183$padj < 0.01, na.rm = TRUE)))

# Split by direction
sig_up <- which(res_183$padj < 0.05 & res_183$log2FoldChange > 0)
sig_down <- which(res_183$padj < 0.05 & res_183$log2FoldChange < 0)
cat(sprintf("  Up at 128k: %d\n", length(sig_up)))
cat(sprintf("  Down at 128k: %d\n", length(sig_down)))

# ══════════════════════════════════════════════════════════════════════════════
# Extract dose profiles of significant 183 genes (all 6 doses)
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Extracting dose profiles of 183-significant genes ──\n")

# Get all 183 samples (all doses) for size factors
idx_183_all <- which(lut_filt$construct == "PRNP183")
lut_183_all <- lut_filt[idx_183_all, ]

# Simple size factors for 183
count_183_all <- count_mat[, idx_183_all]
colnames(count_183_all) <- paste0("A", seq_len(ncol(count_183_all)))
dds_183_all <- DESeqDataSetFromMatrix(
  count_183_all,
  data.frame(dose = factor(lut_183_all$MOI), row.names = colnames(count_183_all)),
  ~ 1)
dds_183_all <- estimateSizeFactors(dds_183_all)
nc_183 <- counts(dds_183_all, normalized = TRUE)

unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)

# Dose-level means for significant genes, as fraction of baseline (0k)
sig_ids <- rownames(res_183)[c(sig_up, sig_down)]
sig_ids <- intersect(sig_ids, rownames(nc_183))

profile_mat <- matrix(NA, nrow = length(sig_ids), ncol = n_doses)
direction <- numeric(length(sig_ids))  # +1 = up, -1 = down

for (gi in seq_along(sig_ids)) {
  gid <- sig_ids[gi]
  baseline <- mean(nc_183[gid, lut_183_all$MOI == 0])
  if (baseline < 1) baseline <- 1

  for (di in seq_along(unique_mois)) {
    d <- unique_mois[di]
    samps <- which(lut_183_all$MOI == d)
    profile_mat[gi, di] <- mean(nc_183[gid, samps]) / baseline
  }

  direction[gi] <- sign(res_183[gid, "log2FoldChange"])
}

cat(sprintf("  Sig genes with profiles: %d\n", length(sig_ids)))

# ══════════════════════════════════════════════════════════════════════════════
# Compute mean toxicity curve (absolute effect — fold both directions)
# ══════════════════════════════════════════════════════════════════════════════

# For genes that go UP: profile > 1 at high dose
# For genes that go DOWN: profile < 1 at high dose
# To get a single "toxicity magnitude" curve, use |log2(frac)| weighted mean

log2_profiles <- log2(pmax(profile_mat, 0.01))
abs_log2 <- abs(log2_profiles)

# Weighted by effect size (larger effects = more informative)
weights_183 <- abs(res_183[sig_ids, "log2FoldChange"])
weights_183[is.na(weights_183)] <- 0

# Weighted mean of absolute log2 FC at each dose
tox_magnitude <- colSums(abs_log2 * weights_183) / sum(weights_183)

# Also compute signed mean for up and down separately
up_idx <- which(direction > 0)
down_idx <- which(direction < 0)

if (length(up_idx) > 1) {
  w_up <- weights_183[up_idx]
  tox_up <- colSums(log2_profiles[up_idx, ] * w_up) / sum(w_up)
} else {
  tox_up <- rep(0, n_doses)
}

if (length(down_idx) > 1) {
  w_down <- weights_183[down_idx]
  tox_down <- colSums(log2_profiles[down_idx, ] * w_down) / sum(w_down)
} else {
  tox_down <- rep(0, n_doses)
}

cat(sprintf("\nTox magnitude (|log2 FC|):  %s\n",
            paste(sprintf("%.4f", tox_magnitude), collapse = ", ")))
cat(sprintf("Tox up mean (log2 frac):   %s\n",
            paste(sprintf("%.4f", tox_up), collapse = ", ")))
cat(sprintf("Tox down mean (log2 frac): %s\n",
            paste(sprintf("%.4f", tox_down), collapse = ", ")))

# Normalize magnitude curve
tox_shape <- tox_magnitude / sqrt(sum(tox_magnitude^2))
cat(sprintf("Tox shape (normalized):    %s\n",
            paste(sprintf("%.4f", tox_shape), collapse = ", ")))

# Compare with PRNP
prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
idx_173_all <- which(lut_filt$construct == "PRNP173")
lut_173_all <- lut_filt[idx_173_all, ]

# Quick size factors for all samples
dds_all <- DESeqDataSetFromMatrix(
  count_mat,
  data.frame(x = rep(1, ncol(count_mat)), row.names = colnames(count_mat)),
  ~ 1)
dds_all <- estimateSizeFactors(dds_all)
nc_all <- counts(dds_all, normalized = TRUE)

prnp_fc <- numeric(n_doses)
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act <- nc_all[prnp_id, idx_173_all[lut_173_all$MOI == d]]
  ref <- nc_all[prnp_id, idx_183_all[lut_183_all$MOI == d]]
  prnp_fc[di] <- log2(max(mean(act), 0.5) / max(mean(ref), 0.5))
}

prnp_shape <- abs(prnp_fc) / sqrt(sum(prnp_fc^2))
cat(sprintf("\nPRNP |FC| (normalized):    %s\n",
            paste(sprintf("%.4f", prnp_shape), collapse = ", ")))
cat(sprintf("Cor(tox_magnitude, |PRNP|): %.3f\n", cor(tox_magnitude, abs(prnp_fc))))
cat(sprintf("Cor(tox_magnitude, doses):  %.3f\n", cor(tox_magnitude, seq_along(unique_mois))))

# ══════════════════════════════════════════════════════════════════════════════
# Rerun two-signal model with this toxicity shape
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Two-signal model with 183-derived toxicity shape ──\n")

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

# Covariates for ALL samples
charm_covar <- numeric(nrow(lut_filt))
tox_covar <- numeric(nrow(lut_filt))

for (i in seq_len(nrow(lut_filt))) {
  di <- which(unique_mois == lut_filt$MOI[i])
  if (lut_filt$construct[i] == "PRNP173") {
    charm_covar[i] <- prnp_fc[di]      # PRNP log2 FC template (signed)
    tox_covar[i] <- tox_magnitude[di]   # toxicity magnitude template
  }
}

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  charm = charm_covar,
  tox = tox_covar,
  row.names = colnames(count_mat)
)

# Test charm controlling for tox
keep_all <- rowSums(count_mat >= 10) >= 6
dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose + tox + charm)
dds <- dds[keep_all, ]
dds <- DESeq(dds, test = "LRT", reduced = ~ construct + dose + tox, quiet = TRUE)
res_charm <- results(dds, name = "charm")
shrunk <- lfcShrink(dds, coef = "charm", type = "ashr", quiet = TRUE)

# Test tox controlling for charm
dds_t <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose + charm + tox)
dds_t <- dds_t[keep_all, ]
dds_t <- DESeq(dds_t, test = "LRT", reduced = ~ construct + dose + charm, quiet = TRUE)
res_tox_test <- results(dds_t, name = "tox")

results_df <- tibble(
  gene_id = rownames(res_charm),
  gene = gene_display[rownames(res_charm)],
  charm_lfc = shrunk$log2FoldChange,
  charm_fdr = res_charm$padj,
  tox_fdr = res_tox_test$padj
) %>% arrange(res_charm$pvalue)

n_charm <- sum(results_df$charm_fdr < 0.05 & results_df$charm_lfc > 0.1, na.rm = TRUE)
n_tox <- sum(results_df$tox_fdr < 0.05, na.rm = TRUE)
cat(sprintf("\nCHARM hits (FDR<0.05, lfc>0.1): %d\n", n_charm))
cat(sprintf("Tox hits (FDR<0.05): %d\n", n_tox))

cat(sprintf("\n%s\n", strrep("=", 100)))
cat(sprintf("%-5s %-15s %8s %10s %10s %4s\n",
            "Rank", "Gene", "charm_lfc", "charm_FDR", "tox_FDR", "TP"))
cat(strrep("-", 100), "\n")

top <- results_df %>% filter(charm_lfc > 0 | gene %in% TPS) %>% head(50)
for (i in 1:nrow(top)) {
  r <- top[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %8.4f %10.2e %10.2e %4s\n",
              i, r$gene, r$charm_lfc, r$charm_fdr, r$tox_fdr, tp))
}

cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- results_df %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  cat(sprintf("  %-10s  charm: lfc=%.4f FDR=%.2e  |  tox FDR=%.2e\n",
              gene, r$charm_lfc[1], r$charm_fdr[1], r$tox_fdr[1]))
}
