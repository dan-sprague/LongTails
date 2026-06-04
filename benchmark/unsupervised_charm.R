#!/usr/bin/env Rscript
# Unsupervised discovery of CHARM and AAV patterns via SVD on
# dose-level construct divergence profiles.
#
# Input: for each gene, 6 dose-level log2(PRNP173/PRNP183) values
# SVD on this genes × doses matrix reveals dominant patterns.

suppressMessages(library(DESeq2))
library(tidyverse)

# ── Load and normalize ────────────────────────────────────────────────────────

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
storage.mode(count_mat) <- "integer"

gene_display <- setNames(expr_raw$gene_name, expr_raw$gene_id)

# Simple size factors
col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  row.names = paste0("S", 1:nrow(lut_filt))
)
colnames(count_mat) <- rownames(col_data)

dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ 1)
dds <- estimateSizeFactors(dds)
nc <- counts(dds, normalized = TRUE)

keep <- rowSums(nc >= 10) >= 12  # expressed in at least 12 samples
nc <- nc[keep, ]
cat(sprintf("Genes: %d\n", nrow(nc)))

# ── Build stacked dose-level matrix (genes × 12: 6 doses × 2 constructs) ─────
#
# Each gene has 12 values: log2 fold change relative to its own dose-0 mean,
# for both constructs. This preserves both AAV (shared) and CHARM (173-only).

unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)

idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")
lut_173 <- lut_filt[idx_173, ]
lut_183 <- lut_filt[idx_183, ]

# Dose-level means per construct, normalized to dose-0
mat_12 <- matrix(NA, nrow = nrow(nc), ncol = 2 * n_doses)
rownames(mat_12) <- rownames(nc)
col_labels <- c(paste0("173_", unique_mois), paste0("183_", unique_mois))
colnames(mat_12) <- col_labels

d0_173 <- idx_173[lut_173$MOI == 0]
d0_183 <- idx_183[lut_183$MOI == 0]
base_173 <- pmax(rowMeans(nc[, d0_173, drop = FALSE]), 0.5)
base_183 <- pmax(rowMeans(nc[, d0_183, drop = FALSE]), 0.5)

for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act_idx <- idx_173[lut_173$MOI == d]
  ref_idx <- idx_183[lut_183$MOI == d]
  mean_act <- pmax(rowMeans(nc[, act_idx, drop = FALSE]), 0.5)
  mean_ref <- pmax(rowMeans(nc[, ref_idx, drop = FALSE]), 0.5)
  mat_12[, di]           <- log2(mean_act / base_173)  # 173 FC vs dose-0
  mat_12[, n_doses + di] <- log2(mean_ref / base_183)  # 183 FC vs dose-0
}

# Center each gene (remove row mean)
mat_centered <- mat_12 - rowMeans(mat_12)

cat(sprintf("Stacked matrix: %d genes × %d columns (6 doses × 2 constructs)\n",
            nrow(mat_centered), ncol(mat_centered)))

# ── SVD ───────────────────────────────────────────────────────────────────────

svd_result <- svd(mat_centered)

# Variance explained
var_explained <- svd_result$d^2 / sum(svd_result$d^2)
cat("\nSVD variance explained:\n")
for (k in 1:min(8, ncol(mat_centered))) {
  cat(sprintf("  PC%d: %.1f%% (cumulative: %.1f%%)\n",
              k, var_explained[k] * 100, sum(var_explained[1:k]) * 100))
}

# Right singular vectors (column loadings: 6 doses × 2 constructs)
cat("\nColumn loadings (right singular vectors):\n")
cat(sprintf("  %-12s", "Column"))
for (k in 1:min(5, ncol(mat_centered))) cat(sprintf("%8s", paste0("PC", k)))
cat("\n")
for (ci in seq_along(col_labels)) {
  cat(sprintf("  %-12s", col_labels[ci]))
  for (k in 1:min(5, ncol(mat_centered))) {
    cat(sprintf("%8.3f", svd_result$v[ci, k]))
  }
  cat("\n")
}

# Gene scores (left singular vectors × singular values)
gene_scores <- svd_result$u %*% diag(svd_result$d)
rownames(gene_scores) <- rownames(mat_centered)

# ── Identify PRNP and known TPs ──────────────────────────────────────────────

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")
tp_ids <- sapply(TPS, function(g) {
  expr_raw$gene_id[which(expr_raw$gene_name == g)[1]]
})

cat("\nTrue positives in PC space:\n")
cat(sprintf("  %-10s %8s %8s %8s %8s\n", "Gene", "PC1", "PC2", "PC3", "PC4"))
for (i in seq_along(TPS)) {
  gid <- tp_ids[i]
  if (gid %in% rownames(gene_scores)) {
    cat(sprintf("  %-10s %8.3f %8.3f %8.3f %8.3f\n",
                TPS[i],
                gene_scores[gid, 1], gene_scores[gid, 2],
                gene_scores[gid, 3], gene_scores[gid, 4]))
  }
}

# ── Top genes by |PC1| and |PC2| ─────────────────────────────────────────────

for (pc in 1:3) {
  scores_pc <- gene_scores[, pc]

  # Top positive
  top_pos <- head(order(scores_pc, decreasing = TRUE), 20)
  # Top negative
  top_neg <- head(order(scores_pc), 20)

  cat(sprintf("\n── PC%d: top positive (n=20) ──\n", pc))
  cat(sprintf("  %-15s %8s  dose profile\n", "Gene", paste0("PC", pc)))
  for (idx in top_pos) {
    gid <- rownames(gene_scores)[idx]
    gname <- ifelse(is.na(gene_display[gid]), gid, gene_display[gid])
    tp <- ifelse(gname %in% TPS, "***", "")
    prof_173 <- paste(sprintf("%.2f", mat_12[idx, 1:n_doses]), collapse = " ")
    prof_183 <- paste(sprintf("%.2f", mat_12[idx, (n_doses+1):(2*n_doses)]), collapse = " ")
    cat(sprintf("  %-15s %8.3f  173:[%s]  183:[%s] %s\n",
                gname, scores_pc[idx], prof_173, prof_183, tp))
  }

  cat(sprintf("\n── PC%d: top negative (n=20) ──\n", pc))
  cat(sprintf("  %-15s %8s\n", "Gene", paste0("PC", pc)))
  for (idx in top_neg) {
    gid <- rownames(gene_scores)[idx]
    gname <- ifelse(is.na(gene_display[gid]), gid, gene_display[gid])
    tp <- ifelse(gname %in% TPS, "***", "")
    prof_173 <- paste(sprintf("%.2f", mat_12[idx, 1:n_doses]), collapse = " ")
    prof_183 <- paste(sprintf("%.2f", mat_12[idx, (n_doses+1):(2*n_doses)]), collapse = " ")
    cat(sprintf("  %-15s %8.3f  173:[%s]  183:[%s] %s\n",
                gname, scores_pc[idx], prof_173, prof_183, tp))
  }
}

# ── Correlation of each PC with PRNP's profile ───────────────────────────────

prnp_id <- tp_ids["PRNP"]
prnp_profile <- mat_centered[prnp_id, ]

cat("\nCorrelation of each PC's column loading with PRNP's centered profile:\n")
for (k in 1:min(5, ncol(mat_centered))) {
  r <- cor(svd_result$v[, k], as.numeric(prnp_profile))
  cat(sprintf("  PC%d: r = %.4f\n", k, r))
}

# ── Interpret PCs: which is AAV vs CHARM? ─────────────────────────────────────

cat("\n── PC interpretation ──\n")
for (k in 1:min(4, ncol(mat_centered))) {
  v <- svd_result$v[, k]
  v_173 <- v[1:n_doses]
  v_183 <- v[(n_doses+1):(2*n_doses)]
  shared <- cor(v_173, v_183)
  diff <- sum(abs(v_173 - v_183))
  cat(sprintf("  PC%d: cor(173_loading, 183_loading) = %.3f  |diff| = %.3f  → %s\n",
              k, shared, diff,
              ifelse(shared > 0.5, "SHARED (AAV-like)",
              ifelse(shared < -0.5, "DIVERGENT (CHARM-like)", "MIXED"))))
}

cat("\n── Summary ──\n")
cat(sprintf("Genes: %d, Columns: %d (6 doses × 2 constructs)\n",
            nrow(mat_centered), ncol(mat_centered)))
cat(sprintf("PC1 explains %.1f%%, PC2 %.1f%%, PC3 %.1f%%\n",
            var_explained[1]*100, var_explained[2]*100, var_explained[3]*100))
