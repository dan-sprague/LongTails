#!/usr/bin/env Rscript
# PCA / NMF on 183 dose profiles to recover the toxicity signal shape

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))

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
  filter(construct == "PRNP183")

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

# DESeq2 VST
dds <- DESeqDataSetFromMatrix(count_mat,
  data.frame(dose = factor(lut_filt$MOI), row.names = colnames(count_mat)), ~ 1)
keep <- rowSums(counts(dds) >= 10) >= 6
dds <- dds[keep, ]
dds <- estimateSizeFactors(dds)
vsd <- varianceStabilizingTransformation(dds, blind = TRUE)

unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)

# ══════════════════════════════════════════════════════════════════════════════
# Approach 1: PCA on dose-level means (VST)
# ══════════════════════════════════════════════════════════════════════════════

cat("── PCA on 183 dose-level means ──\n")

# Compute dose-level means for each gene
vst_mat <- assay(vsd)
dose_means <- matrix(NA, nrow(vst_mat), n_doses)
for (di in seq_along(unique_mois)) {
  idx <- which(lut_filt$MOI == unique_mois[di])
  dose_means[, di] <- rowMeans(vst_mat[, idx])
}

# Center per gene
dose_means_centered <- dose_means - rowMeans(dose_means)

# SVD
sv <- svd(dose_means_centered)

cat(sprintf("Variance explained: %s\n",
            paste(sprintf("%.1f%%", 100 * sv$d^2 / sum(sv$d^2)), collapse = ", ")))

cat("\nPC loadings (dose patterns):\n")
cat(sprintf("  %-6s", "Dose"))
for (d in unique_mois) cat(sprintf(" %8.0f", d))
cat("\n")
for (k in 1:min(5, ncol(sv$v))) {
  cat(sprintf("  PC%-3d", k))
  for (di in 1:n_doses) cat(sprintf(" %8.3f", sv$v[di, k]))
  cat(sprintf("  (%.1f%%)\n", 100 * sv$d[k]^2 / sum(sv$d^2)))
}

# ══════════════════════════════════════════════════════════════════════════════
# Approach 2: PCA on dose-responsive genes only
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── PCA on 183 dose-responsive genes only ──\n")

# DESeq2 LRT for dose effect
dds2 <- DESeqDataSetFromMatrix(counts(dds),
  data.frame(dose = factor(lut_filt$MOI), row.names = colnames(dds)), ~ dose)
dds2 <- estimateSizeFactors(dds2)
dds2 <- DESeq(dds2, test = "LRT", reduced = ~ 1, quiet = TRUE)
res <- results(dds2)

sig_idx <- which(res$padj < 0.05)
cat(sprintf("Dose-responsive in 183: %d genes\n", length(sig_idx)))

if (length(sig_idx) > 10) {
  dm_sig <- dose_means_centered[sig_idx, ]
  sv_sig <- svd(dm_sig)

  cat(sprintf("Variance explained: %s\n",
              paste(sprintf("%.1f%%", 100 * sv_sig$d^2 / sum(sv_sig$d^2)), collapse = ", ")))

  cat("\nPC loadings (dose patterns):\n")
  cat(sprintf("  %-6s", "Dose"))
  for (d in unique_mois) cat(sprintf(" %8.0f", d))
  cat("\n")
  for (k in 1:min(5, ncol(sv_sig$v))) {
    # Orient: positive at high dose
    v <- sv_sig$v[, k]
    if (v[n_doses] < v[1]) v <- -v
    cat(sprintf("  PC%-3d", k))
    for (di in 1:n_doses) cat(sprintf(" %8.3f", v[di]))
    cat(sprintf("  (%.1f%%)\n", 100 * sv_sig$d[k]^2 / sum(sv_sig$d^2)))
  }
}

# ══════════════════════════════════════════════════════════════════════════════
# Approach 3: Signed profiles — separate up and down genes
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Signed dose profiles of 183 sig genes ──\n")

nc <- counts(dds, normalized = TRUE)
sig_gene_ids <- rownames(res)[sig_idx]

up_profiles <- matrix(NA, 0, n_doses)
down_profiles <- matrix(NA, 0, n_doses)

for (gid in sig_gene_ids) {
  baseline <- mean(nc[gid, lut_filt$MOI == 0])
  if (baseline < 5) next
  profile <- sapply(unique_mois, function(d) {
    mean(nc[gid, lut_filt$MOI == d]) / baseline
  })
  lfc <- log2(profile[n_doses])
  if (lfc > 0.3) {
    up_profiles <- rbind(up_profiles, profile)
  } else if (lfc < -0.3) {
    down_profiles <- rbind(down_profiles, profile)
  }
}

cat(sprintf("Up genes: %d, Down genes: %d\n", nrow(up_profiles), nrow(down_profiles)))

cat("\nMean profiles (fraction of baseline):\n")
cat(sprintf("  %-6s", "Dose"))
for (d in unique_mois) cat(sprintf(" %8.0f", d))
cat("\n")

if (nrow(up_profiles) > 0) {
  up_mean <- colMeans(up_profiles)
  cat(sprintf("  Up    "))
  for (di in 1:n_doses) cat(sprintf(" %8.3f", up_mean[di]))
  cat("\n")
}

if (nrow(down_profiles) > 0) {
  down_mean <- colMeans(down_profiles)
  cat(sprintf("  Down  "))
  for (di in 1:n_doses) cat(sprintf(" %8.3f", down_mean[di]))
  cat("\n")
}

# Combined: |log2 deviation|
if (nrow(up_profiles) > 0 && nrow(down_profiles) > 0) {
  all_profiles <- rbind(up_profiles, down_profiles)
  abs_dev <- colMeans(abs(log2(pmax(all_profiles, 0.01))))
  cat(sprintf("  |dev| "))
  for (di in 1:n_doses) cat(sprintf(" %8.3f", abs_dev[di]))
  cat("\n")
}

# ══════════════════════════════════════════════════════════════════════════════
# Approach 4: NMF (rank 2) on fold-change matrix
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── NMF on |log2 FC| of sig genes ──\n")

if (length(sig_idx) > 20) {
  # Build |log2 FC| matrix: genes × doses (non-negative)
  fc_mat <- matrix(NA, length(sig_gene_ids), n_doses)
  for (gi in seq_along(sig_gene_ids)) {
    gid <- sig_gene_ids[gi]
    baseline <- max(mean(nc[gid, lut_filt$MOI == 0]), 0.5)
    for (di in seq_along(unique_mois)) {
      val <- mean(nc[gid, lut_filt$MOI == unique_mois[di]]) / baseline
      fc_mat[gi, di] <- abs(log2(max(val, 0.01)))
    }
  }

  # Simple NMF via alternating least squares (rank 2)
  set.seed(42)
  K <- 2
  n_g <- nrow(fc_mat)
  W <- matrix(abs(rnorm(n_g * K)), n_g, K)  # genes × K
  H <- matrix(abs(rnorm(K * n_doses)), K, n_doses)  # K × doses

  for (iter in 1:200) {
    # Update H
    H <- H * (t(W) %*% fc_mat) / (t(W) %*% W %*% H + 1e-10)
    # Update W
    W <- W * (fc_mat %*% t(H)) / (W %*% H %*% t(H) + 1e-10)
  }

  # Normalize: each row of H to unit sum
  for (k in 1:K) {
    s <- sum(H[k, ])
    H[k, ] <- H[k, ] / s
    W[, k] <- W[, k] * s
  }

  cat("NMF dose factors (H matrix, normalized):\n")
  cat(sprintf("  %-8s", "Dose"))
  for (d in unique_mois) cat(sprintf(" %8.0f", d))
  cat("\n")
  for (k in 1:K) {
    cat(sprintf("  Factor%d", k))
    for (di in 1:n_doses) cat(sprintf(" %8.3f", H[k, di]))
    cat(sprintf("  (mean weight: %.2f)\n", mean(W[, k])))
  }
}
