#!/usr/bin/env Rscript
# Shape test: decompose 5df interaction into 1df template + 4df shape deviation
#
# Three nested models:
#   M0: ~ construct + dose                          (null)
#   M1: ~ construct + dose + prnp_shape             (template: 1df over M0)
#   M2: ~ construct * dose                          (full interaction: 5df over M0, 4df over M1)
#
# LRT(M0 vs M1) = template test (1df): is there a PRNP-shaped effect?
# LRT(M1 vs M2) = shape test (4df): does the interaction deviate from PRNP's shape?
# LRT(M0 vs M2) = omnibus test (5df): is there any interaction?

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))

# ══════════════════════════════════════════════════════════════════════════════
# Load data (same as charm_pipeline.R)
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

# ══════════════════════════════════════════════════════════════════════════════
# Build PRNP template
# ══════════════════════════════════════════════════════════════════════════════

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

# ══════════════════════════════════════════════════════════════════════════════
# Three DESeq2 fits
# ══════════════════════════════════════════════════════════════════════════════

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  prnp_shape = prnp_shape,
  row.names = colnames(count_mat)
)

# M2: full interaction (~ construct * dose)
cat("Fitting M2: ~ construct * dose\n")
dds2 <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct * dose)
keep <- rowSums(counts(dds2) >= 10) >= 6
dds2 <- dds2[keep, ]
dds2 <- DESeq(dds2, test = "LRT", reduced = ~ construct + dose, quiet = TRUE)
res_5df <- results(dds2)  # M0 vs M2: 5df omnibus

# M1: template (~ construct + dose + prnp_shape)
cat("Fitting M1: ~ construct + dose + prnp_shape\n")
dds1 <- DESeqDataSetFromMatrix(count_mat[rownames(dds2), ], col_data, ~ construct + dose + prnp_shape)
dds1 <- DESeq(dds1, test = "LRT", reduced = ~ construct + dose, quiet = TRUE)
res_1df <- results(dds1)  # M0 vs M1: 1df template

# Shape test: M1 vs M2 (4df)
# DESeq2 can't do this directly (prnp_shape not in construct*dose).
# Compute manually: deviance(M1) - deviance(M2) ~ χ²(4)
# Use M2's dispersions for both models.
disp_m2 <- mcols(dds2)$dispersion

cat("Fitting M1 with M2 dispersions for shape test\n")
dds1b <- DESeqDataSetFromMatrix(count_mat[rownames(dds2), ], col_data, ~ construct + dose + prnp_shape)
dds1b <- estimateSizeFactors(dds1b)
dispersions(dds1b) <- disp_m2
dds1b <- nbinomWaldTest(dds1b, quiet = TRUE)

dds2b <- DESeqDataSetFromMatrix(count_mat[rownames(dds2), ], col_data, ~ construct * dose)
dds2b <- estimateSizeFactors(dds2b)
dispersions(dds2b) <- disp_m2
dds2b <- nbinomWaldTest(dds2b, quiet = TRUE)

# Extract deviances and compute 4df LRT manually
dev_m1 <- mcols(dds1b)$deviance
dev_m2 <- mcols(dds2b)$deviance

shape_stat <- pmax(dev_m1 - dev_m2, 0)
shape_pval <- pchisq(shape_stat, df = 4, lower.tail = FALSE)
shape_fdr <- p.adjust(shape_pval, method = "BH")

# Package as a fake results object
res_shape <- data.frame(
  pvalue = shape_pval,
  padj = shape_fdr,
  row.names = rownames(dds2)
)

cat(sprintf("\nGenes tested: %d\n", nrow(dds2)))

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

combined <- tibble(
  gene_id = rownames(res_1df),
  gene = gene_display[rownames(res_1df)],
  # 1df template test (M0 vs M1)
  template_pval = res_1df$pvalue,
  template_fdr = res_1df$padj,
  template_lfc = res_1df$log2FoldChange,
  # 5df omnibus (M0 vs M2)
  omnibus_pval = res_5df$pvalue,
  omnibus_fdr = res_5df$padj,
  # 4df shape deviation (M1 vs M2)
  shape_pval = res_shape$pvalue,
  shape_fdr = res_shape$padj
) %>%
  arrange(template_pval)

# Summary
n_template <- sum(combined$template_fdr < 0.05, na.rm = TRUE)
n_omnibus <- sum(combined$omnibus_fdr < 0.05, na.rm = TRUE)
n_shape_sig <- sum(combined$shape_fdr < 0.05, na.rm = TRUE)

cat(sprintf("\n1df template FDR<0.05:     %d\n", n_template))
cat(sprintf("5df omnibus FDR<0.05:      %d\n", n_omnibus))
cat(sprintf("4df shape deviation FDR<0.05: %d  (these DON'T match PRNP shape)\n", n_shape_sig))

# Template hits that PASS shape test (shape_fdr >= 0.05 = shape is consistent with PRNP)
charm_confirmed <- combined %>%
  filter(template_fdr < 0.05, template_lfc > 0,
         (shape_fdr >= 0.05 | is.na(shape_fdr)),
         gene != "PRNP")

# Template hits that FAIL shape test (shape is NOT consistent with PRNP)
charm_rejected <- combined %>%
  filter(template_fdr < 0.05, template_lfc > 0,
         shape_fdr < 0.05,
         gene != "PRNP")

cat(sprintf("\nTemplate hits (coef>0, FDR<0.05):  %d\n",
            sum(combined$template_fdr < 0.05 & combined$template_lfc > 0 & combined$gene != "PRNP", na.rm = TRUE)))
cat(sprintf("  Shape consistent (4df FDR≥0.05): %d  ← CHARM off-targets\n", nrow(charm_confirmed)))
cat(sprintf("  Shape deviates (4df FDR<0.05):   %d  ← NOT PRNP-shaped, potential tox\n", nrow(charm_rejected)))

# Display
cat(sprintf("\n%s\n", strrep("=", 130)))
cat("TOP TEMPLATE HITS WITH SHAPE TEST\n")
cat(sprintf("%-5s %-15s %10s %10s %10s %10s %10s %6s %4s\n",
            "Rank", "Gene", "tmpl_LFC", "tmpl_FDR", "omni_FDR", "shape_FDR", "shape_ok", "class", "TP"))
cat(strrep("-", 130), "\n")

top <- combined %>%
  filter(template_lfc > 0 | gene %in% TPS, !is.na(template_fdr)) %>%
  arrange(template_pval) %>%
  head(50)

for (i in 1:nrow(top)) {
  r <- top[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  shape_ok <- ifelse(is.na(r$shape_fdr), "NA",
                     ifelse(r$shape_fdr >= 0.05, "YES", "NO"))
  cls <- ifelse(is.na(r$shape_fdr), "?",
                ifelse(r$shape_fdr >= 0.05, "CHARM", "tox?"))
  cat(sprintf("%-5d %-15s %10.4f %10.2e %10.2e %10.2e %10s %6s %4s\n",
              i, r$gene, r$template_lfc, r$template_fdr, r$omnibus_fdr,
              r$shape_fdr, shape_ok, cls, tp))
}

# TPs
cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- combined %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  shape_ok <- ifelse(is.na(r$shape_fdr[1]), "NA",
                     ifelse(r$shape_fdr[1] >= 0.05, "YES", "NO"))
  cat(sprintf("  %-10s  template FDR=%.2e  shape FDR=%.2e  shape_ok=%s\n",
              gene, r$template_fdr[1], r$shape_fdr[1], shape_ok))
}

# Omnibus hits NOT in template (pure interaction, non-PRNP-shaped)
omnibus_only <- combined %>%
  filter(omnibus_fdr < 0.05, (template_fdr >= 0.05 | is.na(template_fdr)))

cat(sprintf("\nOmnibus-only hits (5df sig, template not sig): %d\n", nrow(omnibus_only)))
if (nrow(omnibus_only) > 0) {
  cat("  Top 20:\n")
  oo <- omnibus_only %>% arrange(omnibus_pval) %>% head(20)
  for (i in 1:nrow(oo)) {
    r <- oo[i, ]
    cat(sprintf("    %-15s omnibus FDR=%.2e  template FDR=%.2e  shape FDR=%.2e\n",
                r$gene, r$omnibus_fdr, r$template_fdr, r$shape_fdr))
  }
}
