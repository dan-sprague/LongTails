#!/usr/bin/env Rscript
# Two-stage CHARM detection:
#   1. DESeq2 interaction LRT → FDR for construct×dose interaction
#   2. NLS sigmoid R² on all genes → empirical Bayes local FDR for sigmoid shape
#   Combined: both FDRs must be small.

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

cat(sprintf("Samples: %d\nGenes: %d\n", nrow(lut_filt), nrow(count_mat)))

# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: DESeq2 interaction LRT
# ══════════════════════════════════════════════════════════════════════════════

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  row.names = colnames(count_mat)
)

dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct * dose)
keep <- rowSums(counts(dds) >= 10) >= 6
dds <- dds[keep, ]
cat(sprintf("After filtering: %d genes\n", nrow(dds)))

cat("\nStage 1: DESeq2 interaction LRT...\n")
t0 <- proc.time()["elapsed"]
dds <- DESeq(dds, test = "LRT", reduced = ~ construct + dose, quiet = TRUE)
t1 <- as.numeric(proc.time()["elapsed"] - t0)
cat(sprintf("Done in %.1f seconds\n", t1))

deseq_res <- results(dds, tidy = TRUE) %>%
  rename(gene_id = row) %>%
  mutate(gene = ifelse(is.na(gene_display[gene_id]), gene_id, gene_display[gene_id]))

# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: NLS sigmoid R² on ALL genes (reference-normalized)
# ══════════════════════════════════════════════════════════════════════════════

cat("\nStage 2: NLS sigmoid R² on all genes...\n")
t0 <- proc.time()["elapsed"]

lut_173 <- lut_filt %>% filter(construct == "PRNP173")
lut_183 <- lut_filt %>% filter(construct == "PRNP183")
idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")

norm_counts <- counts(dds, normalized = TRUE)
kept_ids <- rownames(norm_counts)
unique_mois <- sort(unique(lut_173$MOI))

# Precompute reference means per gene per dose
ref_means <- list()
for (d in unique_mois) {
  ref_idx <- idx_183[lut_183$MOI == d]
  ref_means[[as.character(d)]] <- rowMeans(norm_counts[, ref_idx, drop = FALSE])
}

# Build reference-normalized log-ratio matrix for PRNP173 samples
n_173 <- length(idx_173)
logdose_vec <- log2(lut_173$MOI + 1)

r2_results <- tibble(
  gene_id = character(),
  r2 = numeric(),
  emax = numeric(),
  logec50 = numeric()
)

for (gi in seq_along(kept_ids)) {
  gid <- kept_ids[gi]

  log_ratios <- numeric(n_173)
  for (i in seq_len(n_173)) {
    si <- idx_173[i]
    d <- lut_173$MOI[i]
    rm <- max(ref_means[[as.character(d)]][gi], 0.1)
    log_ratios[i] <- log2(max(norm_counts[gid, si], 0.5) / rm)
  }

  fc_data <- data.frame(logdose = logdose_vec, log_ratio = log_ratios)

  # Null: intercept only (no dose effect)
  fit_null <- lm(log_ratio ~ 1, data = fc_data)
  rss_null <- sum(residuals(fit_null)^2)

  # Saturated: free mean per dose
  fit_sat <- lm(log_ratio ~ factor(logdose), data = fc_data)
  rss_sat <- sum(residuals(fit_sat)^2)

  # 3PL sigmoid
  fit_sig <- tryCatch(
    nls(log_ratio ~ offset + emax / (1 + exp(-(logdose - logec50))),
        data = fc_data,
        start = list(offset = 0, emax = -0.5, logec50 = median(logdose_vec)),
        control = nls.control(maxiter = 100, warnOnly = TRUE)),
    error = function(e) NULL
  )

  if (is.null(fit_sig)) {
    fit_sig <- tryCatch(
      nls(log_ratio ~ offset + emax / (1 + exp(-(logdose - logec50))),
          data = fc_data,
          start = list(offset = 0, emax = -0.5, logec50 = median(logdose_vec)),
          lower = c(offset = -5, emax = -10, logec50 = 0),
          upper = c(offset = 5, emax = 10, logec50 = 20),
          algorithm = "port",
          control = nls.control(maxiter = 100, warnOnly = TRUE)),
      error = function(e) NULL
    )
  }

  if (is.null(fit_sig)) {
    r2_results <- bind_rows(r2_results, tibble(
      gene_id = gid, r2 = 0, emax = 0, logec50 = NA_real_))
    next
  }

  rss_sig <- sum(residuals(fit_sig)^2)

  # Deviance R² = (RSS_null - RSS_sigmoid) / (RSS_null - RSS_saturated)
  # "What fraction of the explainable variance does the sigmoid capture?"
  denom <- rss_null - rss_sat
  r2 <- if (denom > 1e-20) max((rss_null - rss_sig) / denom, 0) else 0
  params <- coef(fit_sig)

  # Debug: print first few genes and TPs
  gname <- if (!is.na(gene_display[gid])) gene_display[gid] else gid
  if (gi <= 3 || gname %in% c("PRNP", "CXCL1", "CXCL6")) {
    cat(sprintf("  DEBUG %s: rss_null=%.3f rss_sig=%.3f rss_sat=%.3f R2=%.4f emax=%.3f\n",
                gname, rss_null, rss_sig, rss_sat, r2, params["emax"]))
  }

  r2_results <- bind_rows(r2_results, tibble(
    gene_id = gid, r2 = r2,
    emax = params["emax"], logec50 = params["logec50"]))

  if (gi %% 2000 == 0) cat(sprintf("  %d / %d\n", gi, length(kept_ids)))
}

t2 <- as.numeric(proc.time()["elapsed"] - t0)
cat(sprintf("Done in %.1f seconds (%d genes)\n", t2, nrow(r2_results)))

# ══════════════════════════════════════════════════════════════════════════════
# Empirical Bayes on R² values
#
# Fit a Beta mixture: null component (low R², most genes) + signal component
# Use the bulk of the distribution as the empirical null.
# Local FDR = P(null | R²_i)
# ══════════════════════════════════════════════════════════════════════════════

cat("\nEmpirical Bayes on R² values...\n")

r2_vals <- r2_results$r2
r2_vals[is.na(r2_vals)] <- 0

# Fit null distribution: central 50% of R² values → Beta(a, b)
r2_mid <- r2_vals[r2_vals > quantile(r2_vals, 0.25) & r2_vals < quantile(r2_vals, 0.75)]
r2_mid <- pmax(r2_mid, 1e-6)
r2_mid <- pmin(r2_mid, 1 - 1e-6)

# Method of moments for Beta
m <- mean(r2_mid)
v <- var(r2_mid)
a_null <- m * (m * (1 - m) / v - 1)
b_null <- (1 - m) * (m * (1 - m) / v - 1)
a_null <- max(a_null, 0.5)
b_null <- max(b_null, 0.5)

cat(sprintf("  Null Beta(%.2f, %.2f): mean=%.3f\n", a_null, b_null, a_null/(a_null+b_null)))

# Estimate π0 (fraction of nulls) using the central density
pi0 <- min(mean(r2_vals < quantile(r2_vals, 0.9)) / pbeta(quantile(r2_vals, 0.9), a_null, b_null), 1)
cat(sprintf("  Estimated π0: %.3f\n", pi0))

# Local FDR: lfdr = π0 * f_null(r2) / f_marginal(r2)
# f_marginal estimated via kernel density on [0,1]
f_null <- dbeta(pmin(pmax(r2_vals, 1e-6), 1-1e-6), a_null, b_null)
f_marg <- density(r2_vals, from = 0, to = 1, n = 1024, bw = 0.03)
f_marg_at_r2 <- approx(f_marg$x, f_marg$y, xout = r2_vals, rule = 2)$y
f_marg_at_r2 <- pmax(f_marg_at_r2, 1e-10)

lfdr_r2 <- pmin(pi0 * f_null / f_marg_at_r2, 1)

r2_results$lfdr <- lfdr_r2

cat(sprintf("  R² lfdr < 0.05: %d\n", sum(lfdr_r2 < 0.05)))
cat(sprintf("  R² lfdr < 0.20: %d\n", sum(lfdr_r2 < 0.20)))

# ══════════════════════════════════════════════════════════════════════════════
# Combine: DESeq2 FDR + R² local FDR
# ══════════════════════════════════════════════════════════════════════════════

combined <- deseq_res %>%
  inner_join(r2_results, by = "gene_id") %>%
  mutate(
    gene = ifelse(is.na(gene_display[gene_id]), gene_id, gene_display[gene_id]),
    ec50_moi = 2^logec50 - 1,
    deseq_fdr = padj,
    r2_lfdr = lfdr,
    # Combined discovery: both FDRs small
    charm_score = -log10(pmax(deseq_fdr, 1e-300)) - log10(pmax(r2_lfdr, 1e-300))
  ) %>%
  arrange(desc(charm_score))

# CHARM candidates: significant interaction AND sigmoid shape AND knockdown
charm_hits <- combined %>%
  filter(deseq_fdr < 0.05, r2_lfdr < 0.20, emax < 0)

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

cat("\n")
cat(strrep("=", 140), "\n")
cat("CHARM CANDIDATES (DESeq2 FDR < 0.05 + R² lfdr < 0.20 + knockdown)\n")
cat(strrep("=", 140), "\n")
cat(sprintf("%-5s %-15s %12s %8s %8s %8s %10s %10s %4s\n",
            "Rank", "Gene", "DESeq2_FDR", "R2", "R2_lfdr", "emax", "logEC50",
            "EC50(MOI)", "TP"))
cat(strrep("-", 140), "\n")

for (i in 1:nrow(charm_hits)) {
  r <- charm_hits[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %12.2e %8.4f %8.4f %8.3f %10.2f %10.0f %4s\n",
              i, r$gene, r$deseq_fdr, r$r2, r$r2_lfdr, r$emax,
              r$logec50, r$ec50_moi, tp))
}

# All DESeq2 significant genes with R² info
cat("\n")
cat(strrep("=", 140), "\n")
cat("ALL DESeq2 FDR < 0.05 GENES WITH R² INFO\n")
cat(strrep("=", 140), "\n")
cat(sprintf("%-5s %-15s %12s %8s %8s %8s %10s %8s %4s\n",
            "Rank", "Gene", "DESeq2_FDR", "R2", "R2_lfdr", "emax", "logEC50",
            "charm", "TP"))
cat(strrep("-", 140), "\n")

deseq_sig <- combined %>% filter(deseq_fdr < 0.05) %>% arrange(pvalue)
for (i in 1:nrow(deseq_sig)) {
  r <- deseq_sig[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  is_charm <- r$r2_lfdr < 0.20 & r$emax < 0
  cat(sprintf("%-5d %-15s %12.2e %8.4f %8.4f %8.3f %10.2f %8s %4s\n",
              i, r$gene, r$deseq_fdr, r$r2, r$r2_lfdr, r$emax,
              r$logec50, ifelse(is_charm, "YES", "no"), tp))
}

cat("\n")
cat(strrep("=", 60), "\n")
cat("KNOWN TRUE POSITIVES\n")
for (gene in TPS) {
  r <- combined %>% filter(gene == !!gene)
  if (nrow(r) == 0) { cat(sprintf("  %-10s NOT FOUND\n", gene)); next }
  is_charm <- r$deseq_fdr[1] < 0.05 & r$r2_lfdr[1] < 0.20 & r$emax[1] < 0
  cat(sprintf("  %-10s  DESeq2=%.2e  R²=%.4f  lfdr=%.4f  emax=%.3f  EC50≈%.0f  CHARM=%s\n",
              gene, r$deseq_fdr[1], r$r2[1], r$r2_lfdr[1], r$emax[1],
              r$ec50_moi[1], ifelse(is_charm, "YES", "no")))
}

cat(sprintf("\n── Summary ──\n"))
cat(sprintf("Stage 1 (DESeq2): %.1fs, FDR<0.05: %d\n", t1, sum(deseq_res$padj < 0.05, na.rm=TRUE)))
cat(sprintf("Stage 2 (NLS R²): %.1fs, lfdr<0.20: %d\n", t2, sum(lfdr_r2 < 0.20)))
cat(sprintf("Combined CHARM hits: %d\n", nrow(charm_hits)))
