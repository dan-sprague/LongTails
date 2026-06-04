#!/usr/bin/env Rscript
# Unsupervised NMF on dose-response profiles to discover AAV and CHARM patterns.
#
# NMF requires non-negative input. Since dose-response fold changes go both
# directions, we split into UP and DOWN channels:
#
#   Matrix: genes × 24 columns (6 doses × 2 constructs × 2 directions)
#   UP channel:   max(log2FC, 0)  — captures upregulation
#   DOWN channel: max(-log2FC, 0) — captures downregulation
#
# NMF factors should separate:
#   - AAV-up: genes that go UP in both constructs at high dose
#   - AAV-down: genes that go DOWN in both constructs at high dose
#   - CHARM: genes that go DOWN in 173 but NOT in 183

suppressMessages(library(DESeq2))
library(tidyverse)
library(NMF)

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
colnames(count_mat) <- paste0("S", 1:ncol(count_mat))
storage.mode(count_mat) <- "integer"

gene_display <- setNames(expr_raw$gene_name, expr_raw$gene_id)

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  row.names = colnames(count_mat)
)
dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose)
dds <- estimateSizeFactors(dds)
nc_raw <- counts(dds, normalized = TRUE)
keep <- rowSums(nc_raw >= 10) >= 12
dds <- dds[keep, ]

cat("Computing VST...\n")
vsd <- varianceStabilizingTransformation(dds, blind = FALSE)
nc <- assay(vsd)
cat(sprintf("Genes (VST): %d\n", nrow(nc)))

# ── Build split UP/DOWN matrix ────────────────────────────────────────────────

unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)

idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")
lut_173 <- lut_filt[idx_173, ]
lut_183 <- lut_filt[idx_183, ]

# Compute log2 FC relative to dose-0 for each construct
d0_173 <- idx_173[lut_173$MOI == 0]
d0_183 <- idx_183[lut_183$MOI == 0]
base_173 <- pmax(rowMeans(nc[, d0_173, drop = FALSE]), 0.5)
base_183 <- pmax(rowMeans(nc[, d0_183, drop = FALSE]), 0.5)

fc_173 <- matrix(0, nrow = nrow(nc), ncol = n_doses)
fc_183 <- matrix(0, nrow = nrow(nc), ncol = n_doses)

for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act_idx <- idx_173[lut_173$MOI == d]
  ref_idx <- idx_183[lut_183$MOI == d]
  fc_173[, di] <- log2(pmax(rowMeans(nc[, act_idx, drop = FALSE]), 0.5) / base_173)
  fc_183[, di] <- log2(pmax(rowMeans(nc[, ref_idx, drop = FALSE]), 0.5) / base_183)
}

# Split into UP and DOWN channels (non-negative)
# Skip dose 0 (always 0 by definition)
use_doses <- 2:n_doses  # doses 500, 2000, 8000, 32000, 128000
n_use <- length(use_doses)

nmf_mat <- cbind(
  pmax(fc_173[, use_doses], 0),   # 173 UP
  pmax(-fc_173[, use_doses], 0),  # 173 DOWN
  pmax(fc_183[, use_doses], 0),   # 183 UP
  pmax(-fc_183[, use_doses], 0)   # 183 DOWN
)

col_names <- c(
  paste0("173up_", unique_mois[use_doses]),
  paste0("173dn_", unique_mois[use_doses]),
  paste0("183up_", unique_mois[use_doses]),
  paste0("183dn_", unique_mois[use_doses])
)
colnames(nmf_mat) <- col_names
rownames(nmf_mat) <- rownames(nc)

# Remove genes with no signal (all near zero)
row_max <- apply(nmf_mat, 1, max)
nmf_mat <- nmf_mat[row_max > 0.1, ]
cat(sprintf("NMF matrix: %d genes × %d columns\n", nrow(nmf_mat), ncol(nmf_mat)))

# ── Run NMF ───────────────────────────────────────────────────────────────────

cat("\nRunning NMF with k=4...\n")
set.seed(42)
nmf_result <- nmf(nmf_mat, rank = 4, method = "brunet", nrun = 10, seed = 42,
                  .options = "v")

W <- basis(nmf_result)   # genes × k (gene loadings)
H <- coef(nmf_result)    # k × columns (factor profiles)

# ── Interpret factors ─────────────────────────────────────────────────────────

cat("\n── Factor profiles (H matrix) ──\n")
cat(sprintf("%-20s", "Column"))
for (k in 1:4) cat(sprintf("%10s", paste0("Factor", k)))
cat("\n")
cat(strrep("-", 60), "\n")
for (ci in seq_along(col_names)) {
  cat(sprintf("%-20s", col_names[ci]))
  for (k in 1:4) cat(sprintf("%10.3f", H[k, ci]))
  cat("\n")
}

# Classify each factor
cat("\n── Factor interpretation ──\n")
for (k in 1:4) {
  h <- H[k, ]
  up_173 <- sum(h[1:n_use])
  dn_173 <- sum(h[(n_use+1):(2*n_use)])
  up_183 <- sum(h[(2*n_use+1):(3*n_use)])
  dn_183 <- sum(h[(3*n_use+1):(4*n_use)])

  direction_173 <- ifelse(up_173 > dn_173, "UP", "DOWN")
  direction_183 <- ifelse(up_183 > dn_183, "UP", "DOWN")
  shared <- (direction_173 == direction_183)

  label <- if (shared && direction_173 == "UP") "AAV-UP"
           else if (shared && direction_173 == "DOWN") "AAV-DOWN"
           else if (!shared && direction_173 == "DOWN") "CHARM-like (173 DOWN, 183 UP/FLAT)"
           else "DIVERGENT (173 UP, 183 DOWN)"

  cat(sprintf("  Factor %d: 173=%s(%.2f/%.2f) 183=%s(%.2f/%.2f) → %s\n",
              k, direction_173, up_173, dn_173,
              direction_183, up_183, dn_183, label))
}

# ── Top genes per factor ──────────────────────────────────────────────────────

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

for (k in 1:4) {
  scores <- W[, k]
  top_idx <- head(order(scores, decreasing = TRUE), 20)

  cat(sprintf("\n── Factor %d: top 20 genes ──\n", k))
  cat(sprintf("  %-15s %8s  173:[doses 500→128k]  183:[doses 500→128k]\n",
              "Gene", paste0("F", k)))
  cat(strrep("-", 100), "\n")

  for (idx in top_idx) {
    gid <- rownames(nmf_mat)[idx]
    gname <- ifelse(is.na(gene_display[gid]), gid, gene_display[gid])
    tp <- ifelse(gname %in% TPS, "***", "")
    gi_row <- which(rownames(nc) == gid)
    prof_173 <- paste(sprintf("%.2f", fc_173[gi_row, use_doses]), collapse = " ")
    prof_183 <- paste(sprintf("%.2f", fc_183[gi_row, use_doses]), collapse = " ")
    cat(sprintf("  %-15s %8.3f  173:[%s]  183:[%s] %s\n",
                gname, scores[idx], prof_173, prof_183, tp))
  }
}

# ── Where are the TPs? ───────────────────────────────────────────────────────

cat("\n── True positives: factor loadings ──\n")
cat(sprintf("  %-10s %8s %8s %8s %8s  dominant\n",
            "Gene", "F1", "F2", "F3", "F4"))
for (gene in TPS) {
  gid <- expr_raw$gene_id[which(expr_raw$gene_name == gene)[1]]
  if (!(gid %in% rownames(W))) {
    cat(sprintf("  %-10s  not found\n", gene))
    next
  }
  w <- W[gid, ]
  dominant <- which.max(w)
  cat(sprintf("  %-10s %8.3f %8.3f %8.3f %8.3f  Factor %d\n",
              gene, w[1], w[2], w[3], w[4], dominant))
}
