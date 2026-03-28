#!/usr/bin/env Rscript
# CHARM detection: test each gene against PRNP's dose-response template.
#
# PRNP's reference-normalized fold change across doses defines the "CHARM shape".
# For each gene, test whether its construct×dose interaction follows that shape:
#
#   Full:    ~ construct + dose + construct:prnp_shape  (1 interaction df)
#   Reduced: ~ construct + dose                         (0 interaction df)
#
# 1-df LRT: "does this gene diverge between constructs in the same pattern as PRNP?"
# Compare to the standard 5-df interaction test.

suppressMessages(library(DESeq2))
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

cat(sprintf("Samples: %d (%d PRNP173, %d PRNP183)\n",
            nrow(lut_filt),
            sum(lut_filt$construct == "PRNP173"),
            sum(lut_filt$construct == "PRNP183")))

# ── Compute PRNP template ────────────────────────────────────────────────────

# PRNP's reference-normalized fold change at each dose
prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
cat(sprintf("PRNP gene_id: %s\n", prnp_id))

lut_173 <- lut_filt %>% filter(construct == "PRNP173")
lut_183 <- lut_filt %>% filter(construct == "PRNP183")
idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")

unique_mois <- sort(unique(lut_filt$MOI))

# Get PRNP normalized counts (use raw counts / simple size factors for template)
prnp_counts <- count_mat[prnp_id, ]

# Compute PRNP dose-level means per construct
prnp_fc <- numeric(length(unique_mois))
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act_idx <- which(lut_filt$construct == "PRNP173" & lut_filt$MOI == d)
  ref_idx <- which(lut_filt$construct == "PRNP183" & lut_filt$MOI == d)
  mean_act <- mean(prnp_counts[act_idx])
  mean_ref <- mean(prnp_counts[ref_idx])
  prnp_fc[di] <- log2(max(mean_act, 0.5) / max(mean_ref, 0.5))
}

cat("\nPRNP template (log2 FC by dose):\n")
for (di in seq_along(unique_mois)) {
  cat(sprintf("  MOI %6.0f: log2FC = %.3f\n", unique_mois[di], prnp_fc[di]))
}

# Create per-sample PRNP shape score:
# For active construct samples: PRNP's fold change at that dose
# For reference construct samples: 0
prnp_shape <- numeric(nrow(lut_filt))
for (i in seq_len(nrow(lut_filt))) {
  if (lut_filt$construct[i] == "PRNP173") {
    di <- which(unique_mois == lut_filt$MOI[i])
    prnp_shape[i] <- prnp_fc[di]
  } else {
    prnp_shape[i] <- 0
  }
}

# ── DESeq2: 1-df PRNP template test ──────────────────────────────────────────

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  prnp_shape = prnp_shape,
  row.names = colnames(count_mat)
)

dds <- DESeqDataSetFromMatrix(count_mat, col_data,
                               ~ construct + dose + prnp_shape)

keep <- rowSums(counts(dds) >= 10) >= 6
dds <- dds[keep, ]
cat(sprintf("\nGenes after filtering: %d\n", nrow(dds)))

# Full model: ~ construct + dose + prnp_shape
# Reduced:    ~ construct + dose
# 1-df LRT on prnp_shape coefficient

cat("\nRunning DESeq2 LRT (1-df PRNP template test)...\n")
t0 <- proc.time()["elapsed"]
dds_template <- DESeq(dds, test = "LRT",
                       reduced = ~ construct + dose, quiet = TRUE)
t1 <- as.numeric(proc.time()["elapsed"] - t0)
cat(sprintf("Done in %.1f seconds\n", t1))

res_template <- results(dds_template, tidy = TRUE) %>%
  rename(gene_id = row) %>%
  mutate(gene = ifelse(is.na(gene_display[gene_id]), gene_id,
                       gene_display[gene_id])) %>%
  arrange(pvalue)

# ── Also run standard 5-df interaction test for comparison ────────────────────

cat("\nRunning DESeq2 LRT (5-df interaction test)...\n")
dds_inter <- DESeqDataSetFromMatrix(count_mat[rownames(dds), ], col_data,
                                     ~ construct * dose)
sizeFactors(dds_inter) <- sizeFactors(dds_template)
dispersions(dds_inter) <- dispersions(dds_template)

# Use pre-computed dispersions, just refit betas
dds_inter <- nbinomLRT(dds_inter, reduced = ~ construct + dose)
t2 <- as.numeric(proc.time()["elapsed"] - t0) - t1

res_inter <- results(dds_inter, tidy = TRUE) %>%
  rename(gene_id = row) %>%
  mutate(gene = ifelse(is.na(gene_display[gene_id]), gene_id,
                       gene_display[gene_id]))

# ── Combined results ─────────────────────────────────────────────────────────

combined <- res_template %>%
  select(gene_id, gene,
         pval_template = pvalue, fdr_template = padj,
         lfc_template = log2FoldChange) %>%
  left_join(
    res_inter %>% select(gene_id,
                          pval_inter = pvalue, fdr_inter = padj,
                          lfc_inter = log2FoldChange),
    by = "gene_id"
  ) %>%
  arrange(pval_template)

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

n_template_05 <- sum(combined$fdr_template < 0.05, na.rm = TRUE)
n_inter_05 <- sum(combined$fdr_inter < 0.05, na.rm = TRUE)

cat(sprintf("\n1-df template FDR < 0.05: %d\n", n_template_05))
cat(sprintf("5-df interaction FDR < 0.05: %d\n", n_inter_05))

cat("\n")
cat(strrep("=", 130), "\n")
cat("TOP 50 GENES: PRNP TEMPLATE TEST (1-df) vs INTERACTION (5-df)\n")
cat(strrep("=", 130), "\n")
cat(sprintf("%-5s %-15s %12s %12s %12s %12s %4s\n",
            "Rank", "Gene", "p_template", "FDR_templ", "p_interact", "FDR_inter", "TP"))
cat(strrep("-", 130), "\n")

for (i in 1:min(50, nrow(combined))) {
  r <- combined[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %12.2e %12.2e %12.2e %12.2e %4s\n",
              i, r$gene,
              r$pval_template, r$fdr_template,
              r$pval_inter, r$fdr_inter, tp))
}

cat("\n")
cat(strrep("=", 60), "\n")
cat("KNOWN TRUE POSITIVES\n")
for (gene in TPS) {
  r <- combined %>% filter(gene == !!gene)
  if (nrow(r) == 0) { cat(sprintf("  %-10s NOT FOUND\n", gene)); next }
  rank_t <- which(combined$gene == gene)[1]
  cat(sprintf("  %-10s template: p=%.2e FDR=%.4f (rank %d) | interaction: p=%.2e FDR=%.4f\n",
              gene,
              r$pval_template[1], r$fdr_template[1], rank_t,
              r$pval_inter[1], r$fdr_inter[1]))
}

# ── Genes gained/lost by template vs interaction ──────────────────────────────

gained <- combined %>%
  filter(fdr_template < 0.05 & (fdr_inter >= 0.05 | is.na(fdr_inter)))
lost <- combined %>%
  filter(fdr_inter < 0.05 & (fdr_template >= 0.05 | is.na(fdr_template)))

cat(sprintf("\nGained by template (FDR<0.05 in template but not interaction): %d\n",
            nrow(gained)))
if (nrow(gained) > 0) {
  for (i in 1:min(20, nrow(gained))) {
    r <- gained[i, ]
    tp <- ifelse(r$gene %in% TPS, "***", "")
    cat(sprintf("  %-15s template=%.2e interaction=%.2e %s\n",
                r$gene, r$fdr_template, r$fdr_inter, tp))
  }
}

cat(sprintf("\nLost by template (FDR<0.05 in interaction but not template): %d\n",
            nrow(lost)))
if (nrow(lost) > 0) {
  for (i in 1:min(20, nrow(lost))) {
    r <- lost[i, ]
    tp <- ifelse(r$gene %in% TPS, "***", "")
    cat(sprintf("  %-15s template=%.2e interaction=%.2e %s\n",
                r$gene, r$fdr_template, r$fdr_inter, tp))
  }
}

# ── Distribution of template coefficients ─────────────────────────────────────

cat("\n")
cat(strrep("=", 80), "\n")
cat("DISTRIBUTION OF PRNP TEMPLATE COEFFICIENTS\n")
cat(strrep("=", 80), "\n")

# Extract the prnp_shape coefficient for every gene
coef_all <- results(dds_template, name = "prnp_shape")
template_coefs <- coef_all$log2FoldChange
template_coefs[is.na(template_coefs)] <- 0

cat(sprintf("\nAll genes (n=%d):\n", length(template_coefs)))
cat(sprintf("  Mean:   %.4f\n", mean(template_coefs)))
cat(sprintf("  Median: %.4f\n", median(template_coefs)))
cat(sprintf("  SD:     %.4f\n", sd(template_coefs)))
cat(sprintf("  Range:  [%.3f, %.3f]\n", min(template_coefs), max(template_coefs)))

qs <- quantile(template_coefs, c(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99))
cat("  Quantiles:\n")
for (q in names(qs)) cat(sprintf("    %s: %.4f\n", q, qs[q]))

# FDR < 0.05 genes
sig_coefs <- coef_all$log2FoldChange[coef_all$padj < 0.05 & !is.na(coef_all$padj)]
cat(sprintf("\nFDR < 0.05 genes (n=%d):\n", length(sig_coefs)))
cat(sprintf("  Mean:   %.4f\n", mean(sig_coefs)))
cat(sprintf("  Median: %.4f\n", median(sig_coefs)))
cat(sprintf("  SD:     %.4f\n", sd(sig_coefs)))
cat(sprintf("  Range:  [%.3f, %.3f]\n", min(sig_coefs), max(sig_coefs)))

# Show TPs
cat("\nTrue positives:\n")
for (gene in TPS) {
  gid <- expr_raw$gene_id[which(expr_raw$gene_name == gene)[1]]
  if (gid %in% rownames(coef_all)) {
    coef_val <- coef_all[gid, "log2FoldChange"]
    cat(sprintf("  %-10s coef = %.4f\n", gene, coef_val))
  }
}

# Histogram bins
cat("\nHistogram of template coefficients (all genes):\n")
breaks <- seq(floor(min(template_coefs)*10)/10, ceiling(max(template_coefs)*10)/10, by=0.05)
h <- hist(template_coefs, breaks=breaks, plot=FALSE)
for (i in seq_along(h$counts)) {
  if (h$counts[i] > 0) {
    cat(sprintf("  [%6.2f, %6.2f): %5d %s\n",
                h$breaks[i], h$breaks[i+1], h$counts[i],
                strrep("#", min(h$counts[i] %/% 20, 60))))
  }
}

cat(sprintf("\n── Summary ──\n"))
cat(sprintf("Template test: %.1fs, 1 df, FDR<0.05: %d\n", t1, n_template_05))
cat(sprintf("Interaction:   5 df, FDR<0.05: %d\n", n_inter_05))
