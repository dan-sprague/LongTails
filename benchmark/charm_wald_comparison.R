#!/usr/bin/env Rscript
# Compare: PRNP template test (all doses) vs DESeq2 Wald test at 32k (0k + 32k only)
#
# The Wald test uses standard DESeq2: just 0k and 32k samples,
# ~ construct design, testing for construct effect.

suppressMessages(library(DESeq2))
library(tidyverse)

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

# ══════════════════════════════════════════════════════════════════════════════
# Test 1: PRNP template test (all doses, all samples)
# ══════════════════════════════════════════════════════════════════════════════

cat("── Test 1: PRNP template (all 6 doses) ──\n")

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

col_data_full <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  prnp_shape = prnp_shape,
  row.names = colnames(count_mat)
)

dds_template <- DESeqDataSetFromMatrix(count_mat, col_data_full, ~ construct + dose + prnp_shape)
keep <- rowSums(counts(dds_template) >= 10) >= 6
dds_template <- dds_template[keep, ]
dds_template <- DESeq(dds_template, test = "LRT", reduced = ~ construct + dose, quiet = TRUE)

res_template <- results(dds_template, name = "prnp_shape")
shrunk_template <- lfcShrink(dds_template, coef = "prnp_shape", type = "ashr", quiet = TRUE)

cat(sprintf("  Genes tested: %d\n", nrow(dds_template)))

# ══════════════════════════════════════════════════════════════════════════════
# Test 2: DESeq2 Wald test at 32k (0k + 32k samples only)
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Test 2: DESeq2 Wald at 32k (0k + 32k only) ──\n")

# Subset to only 0k and 32k samples
wald_idx <- which(lut_filt$MOI %in% c(0, 32000))
lut_wald <- lut_filt[wald_idx, ]

count_mat_wald <- count_mat[, wald_idx]
colnames(count_mat_wald) <- paste0("W", seq_len(ncol(count_mat_wald)))

col_data_wald <- data.frame(
  construct = factor(lut_wald$construct, levels = c("PRNP183", "PRNP173")),
  row.names = colnames(count_mat_wald)
)

dds_wald <- DESeqDataSetFromMatrix(count_mat_wald, col_data_wald, ~ construct)
keep_wald <- rowSums(counts(dds_wald) >= 10) >= 4
dds_wald <- dds_wald[keep_wald, ]
dds_wald <- DESeq(dds_wald, quiet = TRUE)  # default Wald test

res_wald <- results(dds_wald, contrast = c("construct", "PRNP173", "PRNP183"))
shrunk_wald <- lfcShrink(dds_wald, coef = "construct_PRNP173_vs_PRNP183", type = "ashr", quiet = TRUE)

cat(sprintf("  Samples: %d (0k: %d, 32k: %d)\n",
            ncol(count_mat_wald),
            sum(lut_wald$MOI == 0), sum(lut_wald$MOI == 32000)))
cat(sprintf("  Genes tested: %d\n", nrow(dds_wald)))

# ══════════════════════════════════════════════════════════════════════════════
# Compare results
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Comparison ──\n")

# Build unified table
template_df <- tibble(
  gene_id = rownames(res_template),
  gene = gene_display[rownames(res_template)],
  template_lfc = shrunk_template$log2FoldChange,
  template_pval = res_template$pvalue,
  template_fdr = res_template$padj
)

wald_df <- tibble(
  gene_id = rownames(res_wald),
  gene = gene_display[rownames(res_wald)],
  wald_lfc = shrunk_wald$log2FoldChange,
  wald_pval = res_wald$pvalue,
  wald_fdr = res_wald$padj
)

combined <- inner_join(template_df, wald_df, by = c("gene_id", "gene"))

cat(sprintf("Common genes: %d\n", nrow(combined)))

# Summary stats
cat(sprintf("\nTemplate FDR<0.05 & coef>0.1: %d\n",
            sum(combined$template_fdr < 0.05 & combined$template_lfc > 0.1, na.rm = TRUE)))
cat(sprintf("Wald FDR<0.05 & lfc<-0.3:      %d  (negative = 173 lower than 183)\n",
            sum(combined$wald_fdr < 0.05 & combined$wald_lfc < -0.3, na.rm = TRUE)))
cat(sprintf("Wald FDR<0.05 (any direction):  %d\n",
            sum(combined$wald_fdr < 0.05, na.rm = TRUE)))

# Top hits comparison
cat("\n")
cat(strrep("=", 130), "\n")
cat(sprintf("%-5s %-15s %10s %10s %10s %10s %10s %10s %4s\n",
            "Rank", "Gene", "tmpl_lfc", "tmpl_FDR", "tmpl_rank",
            "wald_lfc", "wald_FDR", "wald_rank", "TP"))
cat(strrep("-", 130), "\n")

# Rank by template
combined <- combined %>%
  mutate(
    template_rank = rank(template_pval, ties.method = "min"),
    wald_rank = rank(wald_pval, ties.method = "min")
  ) %>%
  arrange(template_pval)

for (i in 1:min(50, nrow(combined))) {
  r <- combined[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %10.4f %10.2e %10d %10.4f %10.2e %10d %4s\n",
              i, r$gene, r$template_lfc, r$template_fdr, r$template_rank,
              r$wald_lfc, r$wald_fdr, r$wald_rank, tp))
}

# Known TPs
cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- combined %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  cat(sprintf("  %-10s  template: lfc=%.4f FDR=%.2e rank=%d  |  wald: lfc=%.4f FDR=%.2e rank=%d\n",
              gene, r$template_lfc[1], r$template_fdr[1], r$template_rank[1],
              r$wald_lfc[1], r$wald_fdr[1], r$wald_rank[1]))
}

# Genes found by Wald but NOT template (potential toxicity false positives)
wald_only <- combined %>%
  filter(wald_fdr < 0.05, wald_lfc < -0.3,
         (template_fdr >= 0.05 | template_lfc <= 0.1 | is.na(template_fdr)))

cat(sprintf("\n── Wald-only hits (FDR<0.05, lfc<-0.3, NOT in template hits): %d ──\n", nrow(wald_only)))
if (nrow(wald_only) > 0) {
  wald_only <- wald_only %>% arrange(wald_pval)
  cat(sprintf("%-5s %-15s %10s %10s %10s %10s\n",
              "Rank", "Gene", "wald_lfc", "wald_FDR", "tmpl_lfc", "tmpl_FDR"))
  for (i in 1:min(30, nrow(wald_only))) {
    r <- wald_only[i, ]
    cat(sprintf("%-5d %-15s %10.4f %10.2e %10.4f %10.2e\n",
                i, r$gene, r$wald_lfc, r$wald_fdr, r$template_lfc, r$template_fdr))
  }
}

# Genes found by template but NOT wald
template_only <- combined %>%
  filter(template_fdr < 0.05, template_lfc > 0.1,
         (wald_fdr >= 0.05 | wald_lfc >= -0.3 | is.na(wald_fdr)))

cat(sprintf("\n── Template-only hits (FDR<0.05, coef>0.1, NOT in wald hits): %d ──\n", nrow(template_only)))
if (nrow(template_only) > 0) {
  template_only <- template_only %>% arrange(template_pval)
  cat(sprintf("%-5s %-15s %10s %10s %10s %10s\n",
              "Rank", "Gene", "tmpl_lfc", "tmpl_FDR", "wald_lfc", "wald_FDR"))
  for (i in 1:min(30, nrow(template_only))) {
    r <- template_only[i, ]
    cat(sprintf("%-5d %-15s %10.4f %10.2e %10.4f %10.2e\n",
                i, r$gene, r$template_lfc, r$template_fdr, r$wald_lfc, r$wald_fdr))
  }
}
