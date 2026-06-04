#!/usr/bin/env Rscript
# DESeq2 LRT interaction test for CHARM detection.
#
# Full:    ~ construct * dose_factor
# Reduced: ~ construct + dose_factor
# LRT tests whether construct-specific dose effects exist.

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

# Build count matrix (genes × samples)
count_cols <- grep("_count$", names(expr_raw), value = TRUE)
sample_nums <- as.integer(gsub("PMJTDJ_(\\d+)_count", "\\1", count_cols))
col_map <- setNames(count_cols, as.character(sample_nums))

valid_nums <- intersect(sample_nums, lut$num)
lut_filt <- lut %>% filter(num %in% valid_nums) %>% arrange(num)

count_mat <- as.matrix(expr_raw[, col_map[as.character(lut_filt$num)]])
# Use gene_id as rownames (unique), keep gene_name for display
gene_display <- expr_raw$gene_name
rownames(count_mat) <- expr_raw$gene_id
colnames(count_mat) <- paste0("S", seq_len(ncol(count_mat)))
storage.mode(count_mat) <- "integer"

cat(sprintf("Samples: %d (%d PRNP173, %d PRNP183)\n",
            nrow(lut_filt),
            sum(lut_filt$construct == "PRNP173"),
            sum(lut_filt$construct == "PRNP183")))
cat(sprintf("Genes: %d\n", nrow(count_mat)))

# ── DESeq2 ────────────────────────────────────────────────────────────────────

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  row.names = colnames(count_mat)
)

cat("\nBuilding DESeqDataSet...\n")
dds <- DESeqDataSetFromMatrix(
  countData = count_mat,
  colData = col_data,
  design = ~ construct * dose
)

# Filter low-count genes
keep <- rowSums(counts(dds) >= 10) >= 6
dds <- dds[keep, ]
cat(sprintf("Genes after filtering: %d\n", nrow(dds)))

cat("\nRunning DESeq2 LRT (full: ~construct*dose vs reduced: ~construct+dose)...\n")
t0 <- proc.time()["elapsed"]

dds <- DESeq(dds, test = "LRT", reduced = ~ construct + dose, quiet = TRUE)

elapsed <- as.numeric(proc.time()["elapsed"] - t0)
cat(sprintf("Done in %.1f seconds\n", elapsed))

# Map gene IDs to names
id_to_name <- setNames(expr_raw$gene_name, expr_raw$gene_id)

res <- results(dds, tidy = TRUE) %>%
  rename(gene_id = row) %>%
  mutate(gene = ifelse(is.na(id_to_name[gene_id]), gene_id, id_to_name[gene_id])) %>%
  arrange(pvalue)

# ── Results ───────────────────────────────────────────────────────────────────

cat(sprintf("\nFDR < 0.05: %d\n", sum(res$padj < 0.05, na.rm = TRUE)))
cat(sprintf("FDR < 0.01: %d\n", sum(res$padj < 0.01, na.rm = TRUE)))

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

cat("\n")
cat(strrep("=", 100), "\n")
cat("TOP 50 GENES BY INTERACTION LRT\n")
cat(sprintf("%-5s %-15s %12s %12s %10s %4s\n",
            "Rank", "Gene", "pvalue", "padj", "log2FC", "TP"))
cat(strrep("-", 100), "\n")

for (i in 1:min(50, nrow(res))) {
  r <- res[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %12.2e %12.2e %10.3f %4s\n",
              i, r$gene, r$pvalue, r$padj,
              ifelse(is.na(r$log2FoldChange), 0, r$log2FoldChange), tp))
}

cat("\n")
cat(strrep("=", 60), "\n")
cat("KNOWN TRUE POSITIVES\n")
for (gene in TPS) {
  r <- res %>% filter(gene == !!gene)
  if (nrow(r) == 0) {
    cat(sprintf("  %-10s  NOT FOUND\n", gene))
    next
  }
  rank <- which(res$gene == gene)[1]
  cat(sprintf("  %-10s  pval=%.2e  padj=%.4f  lfc=%.3f  rank=%d/%d\n",
              gene, r$pvalue[1], r$padj[1],
              ifelse(is.na(r$log2FoldChange[1]), 0, r$log2FoldChange[1]),
              rank, nrow(res)))
}

# ══════════════════════════════════════════════════════════════════════════════
# Post-hoc: Is the sigmoid indistinguishable from the free interaction?
#
# For each DESeq2-significant gene, fit a 3PL sigmoid on the
# reference-normalized data and compare RSS against the saturated model
# (free mean per dose = the interaction model).
#
# Sigmoid: 3 params (offset, emax, logec50)
# Saturated: 6 params (one mean per dose level)
# F-test or deviance test with df = 6 - 3 = 3
#
# Non-significant p-value → sigmoid is adequate, data indistinguishable
# from a sigmoid dose-response.
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Post-hoc: sigmoid GOF vs free interaction ──\n")

sig_genes <- res %>% filter(padj < 0.05) %>% pull(gene)
sig_ids   <- res %>% filter(padj < 0.05) %>% pull(gene_id)
cat(sprintf("Testing %d FDR<0.05 genes\n", length(sig_genes)))

lut_173 <- lut_filt %>% filter(construct == "PRNP173")
lut_183 <- lut_filt %>% filter(construct == "PRNP183")
idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")

norm_counts <- counts(dds, normalized = TRUE)
unique_mois <- sort(unique(lut_173$MOI))

ref_mean_for_gene <- function(gene_id, dose) {
  ref_idx <- idx_183[lut_183$MOI == dose]
  max(mean(norm_counts[gene_id, ref_idx]), 0.1)
}

gof_results <- tibble(
  gene = character(),
  gene_id = character(),
  emax = numeric(),
  logec50 = numeric(),
  ec50_moi = numeric(),
  rss_sigmoid = numeric(),
  rss_saturated = numeric(),
  gof_F = numeric(),
  gof_pval = numeric(),       # high p → sigmoid adequate
  n = integer()
)

for (gi in seq_along(sig_genes)) {
  g <- sig_genes[gi]
  gid <- sig_ids[gi]
  if (!(gid %in% rownames(norm_counts))) next

  # Build reference-normalized log-ratios for PRNP173
  fc_data <- tibble()
  for (i in seq_along(idx_173)) {
    si <- idx_173[i]
    dose <- lut_173$MOI[i]
    logdose <- log2(dose + 1)
    act_count <- norm_counts[gid, si]
    ref_mean <- ref_mean_for_gene(gid, dose)
    log_ratio <- log2(max(act_count, 0.5) / ref_mean)

    fc_data <- bind_rows(fc_data, tibble(
      logdose = logdose,
      dose_factor = factor(dose),
      log_ratio = log_ratio
    ))
  }

  n <- nrow(fc_data)

  # Saturated model: free mean per dose level (= the interaction model)
  fit_sat <- lm(log_ratio ~ dose_factor, data = fc_data)
  rss_sat <- sum(residuals(fit_sat)^2)
  df_sat <- fit_sat$df.residual  # n - 6

  # 3PL sigmoid: log_ratio ~ offset + emax / (1 + exp(-(logdose - logec50)))
  fit_sig <- tryCatch(
    nls(log_ratio ~ offset + emax / (1 + exp(-(logdose - logec50))),
        data = fc_data,
        start = list(offset = 0, emax = -1, logec50 = median(fc_data$logdose)),
        control = nls.control(maxiter = 200, warnOnly = TRUE)),
    error = function(e) NULL
  )

  if (is.null(fit_sig)) {
    fit_sig <- tryCatch(
      nls(log_ratio ~ offset + emax / (1 + exp(-(logdose - logec50))),
          data = fc_data,
          start = list(offset = 0, emax = -1, logec50 = median(fc_data$logdose)),
          lower = c(offset = -5, emax = -10, logec50 = 0),
          upper = c(offset = 5, emax = 10, logec50 = 20),
          algorithm = "port",
          control = nls.control(maxiter = 200, warnOnly = TRUE)),
      error = function(e) NULL
    )
  }

  if (is.null(fit_sig)) next
  rss_sig <- sum(residuals(fit_sig)^2)
  df_sig <- n - 3  # 3 sigmoid params

  # F-test: does the saturated model significantly improve over sigmoid?
  # F = ((RSS_sig - RSS_sat) / (df_sig - df_sat)) / (RSS_sat / df_sat)
  df_diff <- df_sig - df_sat  # should be 3
  if (df_diff > 0 && rss_sat > 0) {
    F_stat <- ((rss_sig - rss_sat) / df_diff) / (rss_sat / df_sat)
    F_stat <- max(F_stat, 0)
    gof_p <- pf(F_stat, df_diff, df_sat, lower.tail = FALSE)
  } else {
    F_stat <- 0
    gof_p <- 1
  }

  params <- coef(fit_sig)

  gof_results <- bind_rows(gof_results, tibble(
    gene = g,
    gene_id = gid,
    emax = params["emax"],
    logec50 = params["logec50"],
    ec50_moi = 2^params["logec50"] - 1,
    rss_sigmoid = rss_sig,
    rss_saturated = rss_sat,
    gof_F = F_stat,
    gof_pval = gof_p,
    n = n
  ))
}

# Join with DESeq2 results
final <- gof_results %>%
  left_join(res %>% select(gene, pvalue, padj, log2FoldChange), by = "gene") %>%
  arrange(pvalue)

cat("\n")
cat(strrep("=", 140), "\n")
cat("DESeq2 SIGNIFICANT GENES: SIGMOID GOODNESS-OF-FIT\n")
cat("GOF p > 0.05 → data indistinguishable from sigmoid | GOF p < 0.05 → non-sigmoidal\n")
cat(strrep("=", 140), "\n")
cat(sprintf("%-5s %-15s %12s %8s %8s %10s %8s %8s %10s %4s\n",
            "Rank", "Gene", "DESeq2_padj", "emax", "logEC50", "EC50(MOI)",
            "GOF_F", "GOF_p", "verdict", "TP"))
cat(strrep("-", 140), "\n")

for (i in 1:nrow(final)) {
  r <- final[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  verdict <- ifelse(r$gof_pval > 0.05, "SIGMOID", "non-sig")
  cat(sprintf("%-5d %-15s %12.2e %8.3f %8.2f %10.0f %8.2f %8.4f %10s %4s\n",
              i, r$gene, r$padj, r$emax, r$logec50, r$ec50_moi,
              r$gof_F, r$gof_pval, verdict, tp))
}

cat("\n")
cat(strrep("=", 60), "\n")
cat("KNOWN TRUE POSITIVES\n")
for (gene in TPS) {
  r <- final %>% filter(gene == !!gene)
  if (nrow(r) == 0) {
    cat(sprintf("  %-10s  not in FDR<0.05 set\n", gene))
    next
  }
  verdict <- ifelse(r$gof_pval[1] > 0.05, "SIGMOID", "non-sigmoidal")
  cat(sprintf("  %-10s  padj=%.2e  emax=%.3f  EC50≈%.0f  GOF_p=%.4f  %s\n",
              gene, r$padj[1], r$emax[1], r$ec50_moi[1],
              r$gof_pval[1], verdict))
}

n_sigmoid <- sum(final$gof_pval > 0.05)
n_kd_sigmoid <- sum(final$gof_pval > 0.05 & final$emax < 0)
cat(sprintf("\n── Summary ──\n"))
cat(sprintf("DESeq2 LRT time: %.1f seconds\n", elapsed))
cat(sprintf("Total genes tested: %d\n", nrow(res)))
cat(sprintf("DESeq2 FDR < 0.05: %d\n", length(sig_genes)))
cat(sprintf("Sigmoid adequate (GOF p > 0.05): %d\n", n_sigmoid))
cat(sprintf("Sigmoid + knockdown: %d\n", n_kd_sigmoid))
