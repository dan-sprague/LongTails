#!/usr/bin/env Rscript
# Compare: template test (all doses) vs interaction LRT at each individual dose
# For each dose d: samples at 0k + d, design ~ dose * construct, LRT vs ~ dose + construct

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))

source("benchmark/charm_pipeline.R")

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

# Template results (from pipeline)
template_hits <- res_all %>%
  filter(fdr < 0.05, coef > 0.1, gene != "PRNP") %>%
  pull(gene)

cat(sprintf("\n\n%s\n", strrep("=", 100)))
cat(sprintf("TEMPLATE TEST (all 6 doses): %d hits at FDR<0.05, coef>0.1\n", length(template_hits)))

# ══════════════════════════════════════════════════════════════════════════════
# Wald test at 32k ONLY (no 0k): PRNP173 vs PRNP183
# ══════════════════════════════════════════════════════════════════════════════

cat(sprintf("\n%s\n", strrep("=", 100)))
cat("WALD TEST AT 32k ONLY (PRNP173 vs PRNP183, no 0k control)\n")
cat(strrep("-", 100), "\n")

wald32_idx <- which(lut_filt$MOI == 32000)
lut_32 <- lut_filt[wald32_idx, ]
count_mat_32 <- counts(dds)[, wald32_idx]
colnames(count_mat_32) <- paste0("W32_", seq_len(ncol(count_mat_32)))

col_data_32 <- data.frame(
  construct = factor(lut_32$construct, levels = c("PRNP183", "PRNP173")),
  row.names = colnames(count_mat_32)
)

cat(sprintf("  Samples: %d (PRNP173: %d, PRNP183: %d)\n",
            ncol(count_mat_32),
            sum(lut_32$construct == "PRNP173"),
            sum(lut_32$construct == "PRNP183")))

dds_32 <- DESeqDataSetFromMatrix(count_mat_32, col_data_32, ~ construct)
keep_32 <- rowSums(counts(dds_32) >= 10) >= 3
dds_32 <- dds_32[keep_32, ]
dds_32 <- DESeq(dds_32, quiet = TRUE)
res_32 <- results(dds_32, contrast = c("construct", "PRNP173", "PRNP183"))
shrunk_32 <- lfcShrink(dds_32, coef = "construct_PRNP173_vs_PRNP183", type = "ashr", quiet = TRUE)

wald32_df <- tibble(
  gene_id = rownames(res_32),
  gene = gene_display[rownames(res_32)],
  wald32_lfc = shrunk_32$log2FoldChange,
  wald32_pval = res_32$pvalue,
  wald32_fdr = res_32$padj
)

# Hits: FDR < 0.05 and negative LFC (173 lower than 183 = knockdown)
wald32_hits <- wald32_df %>%
  filter(wald32_fdr < 0.05, wald32_lfc < -0.3, gene != "PRNP") %>%
  pull(gene)

cat(sprintf("  Genes tested: %d\n", nrow(res_32)))
cat(sprintf("  FDR<0.05 (any direction): %d\n", sum(res_32$padj < 0.05, na.rm = TRUE)))
cat(sprintf("  FDR<0.05 & lfc<-0.3 (knockdown): %d\n", length(wald32_hits)))

cat("\n  TPs:\n")
for (gene in TPS) {
  r <- wald32_df %>% filter(gene == !!gene)
  if (nrow(r) > 0) {
    cat(sprintf("    %-10s lfc=%.4f FDR=%.2e\n", gene, r$wald32_lfc[1], r$wald32_fdr[1]))
  }
}

# ══════════════════════════════════════════════════════════════════════════════
# Per-dose interaction LRT: for each dose d, use 0k + d samples
# ══════════════════════════════════════════════════════════════════════════════

test_doses <- c(500, 2000, 8000, 32000, 128000)
per_dose_results <- list()

for (d in test_doses) {
  cat(sprintf("\n── Dose: %.0fk ──\n", d/1000))

  dose_idx <- which(lut_filt$MOI %in% c(0, d))
  lut_sub <- lut_filt[dose_idx, ]

  count_sub <- counts(dds)[, dose_idx]
  colnames(count_sub) <- paste0("D", seq_len(ncol(count_sub)))

  col_data_sub <- data.frame(
    construct = factor(lut_sub$construct, levels = c("PRNP183", "PRNP173")),
    dose = factor(lut_sub$MOI),
    row.names = colnames(count_sub)
  )

  cat(sprintf("  Samples: %d (%d per group)\n", ncol(count_sub), ncol(count_sub)/4))

  dds_sub <- DESeqDataSetFromMatrix(count_sub, col_data_sub, ~ dose * construct)
  keep <- rowSums(counts(dds_sub) >= 10) >= 4
  dds_sub <- dds_sub[keep, ]
  dds_sub <- DESeq(dds_sub, test = "LRT", reduced = ~ dose + construct, quiet = TRUE)
  res_sub <- results(dds_sub)

  n_sig <- sum(res_sub$padj < 0.05, na.rm = TRUE)
  cat(sprintf("  Genes tested: %d, FDR<0.05: %d\n", nrow(res_sub), n_sig))

  # Build results tibble
  res_df <- tibble(
    gene_id = rownames(res_sub),
    gene = gene_display[rownames(res_sub)],
    pval = res_sub$pvalue,
    fdr = res_sub$padj,
    lfc = res_sub$log2FoldChange
  ) %>% filter(!is.na(fdr))

  per_dose_results[[as.character(d)]] <- res_df

  # Show TPs
  for (gene in TPS) {
    gid <- expr_raw$gene_id[which(expr_raw$gene_name == gene)[1]]
    if (gid %in% rownames(res_sub)) {
      cat(sprintf("  %-10s FDR=%.2e\n", gene, res_sub[gid, "padj"]))
    }
  }
}

# ══════════════════════════════════════════════════════════════════════════════
# Union of per-dose hits
# ══════════════════════════════════════════════════════════════════════════════

cat(sprintf("\n%s\n", strrep("=", 100)))
cat("PER-DOSE HITS SUMMARY\n")
cat(strrep("-", 100), "\n")

all_dose_hits <- list()
for (d in test_doses) {
  d_str <- as.character(d)
  hits <- per_dose_results[[d_str]] %>%
    filter(fdr < 0.05, !is.na(gene), gene != "PRNP") %>%
    pull(gene)
  all_dose_hits[[d_str]] <- hits
  cat(sprintf("  %6.0fk: %3d hits at FDR<0.05\n", d/1000, length(hits)))
}

union_hits <- unique(unlist(all_dose_hits))
cat(sprintf("\n  Union of all per-dose hits:   %d genes\n", length(union_hits)))
cat(sprintf("  Template test hits:           %d genes\n", length(template_hits)))
cat(sprintf("  Wald 32k-only hits:           %d genes\n", length(wald32_hits)))

# Overlap: template vs per-dose union
in_both <- intersect(union_hits, template_hits)
template_only <- setdiff(template_hits, union_hits)
dose_only <- setdiff(union_hits, template_hits)

# Overlap: template vs wald-32k-only
wald32_in_template <- intersect(wald32_hits, template_hits)
wald32_not_template <- setdiff(wald32_hits, template_hits)

cat(sprintf("\nTemplate vs per-dose union:\n"))
cat(sprintf("  In both:       %d\n", length(in_both)))
cat(sprintf("  Template only: %d\n", length(template_only)))
cat(sprintf("  Per-dose only: %d\n", length(dose_only)))

cat(sprintf("\nTemplate vs Wald 32k-only:\n"))
cat(sprintf("  In both:            %d\n", length(wald32_in_template)))
cat(sprintf("  Wald32 not template: %d\n", length(wald32_not_template)))

if (length(wald32_not_template) > 0) {
  cat("\n  Wald-32k-only genes (not in template hits):\n")
  for (g in wald32_not_template) {
    r_t <- res_all %>% filter(gene == !!g)
    r_w <- wald32_df %>% filter(gene == !!g)
    cat(sprintf("    %-15s  wald32: lfc=%.3f FDR=%.2e  |  template: coef=%.3f FDR=%.2e\n",
                g, r_w$wald32_lfc[1], r_w$wald32_fdr[1],
                ifelse(nrow(r_t)>0, r_t$coef[1], NA),
                ifelse(nrow(r_t)>0, r_t$fdr[1], NA)))
  }
}

# TP detection per dose
cat(sprintf("\n%s\n", strrep("=", 100)))
cat("TRUE POSITIVE DETECTION BY DOSE\n")
cat(strrep("-", 100), "\n")
cat(sprintf("%-10s", "Gene"))
for (d in test_doses) cat(sprintf(" %8dk", d/1000))
cat("  Template\n")

for (gene in TPS) {
  cat(sprintf("%-10s", gene))
  for (d in test_doses) {
    d_str <- as.character(d)
    r <- per_dose_results[[d_str]] %>% filter(gene == !!gene)
    if (nrow(r) > 0 && !is.na(r$fdr[1])) {
      sig <- ifelse(r$fdr[1] < 0.05, "***", sprintf("%.2e", r$fdr[1]))
      cat(sprintf(" %9s", sig))
    } else {
      cat(sprintf(" %9s", "NA"))
    }
  }
  # Template
  r <- res_all %>% filter(gene == !!gene)
  sig <- ifelse(r$fdr[1] < 0.05, "***", sprintf("%.2e", r$fdr[1]))
  cat(sprintf("  %9s", sig))
  cat("\n")
}

# ══════════════════════════════════════════════════════════════════════════════
# Which doses contribute which genes?
# ══════════════════════════════════════════════════════════════════════════════

cat(sprintf("\n%s\n", strrep("=", 100)))
cat("GENES FOUND BY PER-DOSE BUT NOT TEMPLATE (potential false positives)\n")
cat(strrep("-", 100), "\n")

if (length(dose_only) > 0) {
  dose_only_df <- tibble(gene = dose_only) %>%
    mutate(
      found_at = sapply(gene, function(g) {
        doses_found <- c()
        for (d in test_doses) {
          if (g %in% all_dose_hits[[as.character(d)]]) {
            doses_found <- c(doses_found, paste0(d/1000, "k"))
          }
        }
        paste(doses_found, collapse = ", ")
      })
    )
  # Add template FDR
  dose_only_df <- dose_only_df %>%
    left_join(res_all %>% select(gene, template_fdr = fdr, template_coef = coef), by = "gene")

  dose_only_df <- dose_only_df %>% arrange(template_fdr)

  for (i in 1:min(30, nrow(dose_only_df))) {
    r <- dose_only_df[i, ]
    cat(sprintf("  %-15s  found at: %-20s  template: FDR=%.2e coef=%.4f\n",
                r$gene, r$found_at, r$template_fdr, r$template_coef))
  }
}

cat(sprintf("\n%s\n", strrep("=", 100)))
cat("GENES FOUND BY TEMPLATE BUT NOT ANY PER-DOSE TEST\n")
cat(strrep("-", 100), "\n")

if (length(template_only) > 0) {
  template_only_df <- tibble(gene = template_only) %>%
    left_join(res_all %>% select(gene, template_fdr = fdr, template_coef = coef), by = "gene") %>%
    arrange(template_fdr)

  for (i in 1:min(30, nrow(template_only_df))) {
    r <- template_only_df[i, ]
    # Find best per-dose FDR
    best_dose_fdr <- 1
    best_dose <- ""
    for (d in test_doses) {
      rd <- per_dose_results[[as.character(d)]] %>% filter(gene == !!r$gene)
      if (nrow(rd) > 0 && !is.na(rd$fdr[1]) && rd$fdr[1] < best_dose_fdr) {
        best_dose_fdr <- rd$fdr[1]
        best_dose <- paste0(d/1000, "k")
      }
    }
    cat(sprintf("  %-15s  template: FDR=%.2e coef=%.4f  |  best per-dose: %s FDR=%.2e\n",
                r$gene, r$template_fdr, r$template_coef, best_dose, best_dose_fdr))
  }
}
