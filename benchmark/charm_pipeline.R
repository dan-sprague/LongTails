#!/usr/bin/env Rscript
# Full CHARM pipeline: PRNP template → empirical Bayes lfdr → hierarchical 3PL
#
# Stage 1: DESeq2 1-df PRNP template LRT
# Stage 2: Empirical Bayes local FDR on z-scores
# Stage 3: Mixed-effects 3PL on confirmed hits (excl. PRNP)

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

# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: PRNP template test
# ══════════════════════════════════════════════════════════════════════════════

cat("── Stage 1: PRNP template test ──\n")

prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
unique_mois <- sort(unique(lut_filt$MOI))

# PRNP template: unit sigmoid evaluated at each dose
# Fit PRNP's EC50 from its observed log2(active/ref), then use
# sigmoid(logdose - logec50) as the template. Ranges [0, 1].
prnp_fc <- numeric(length(unique_mois))
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act_idx <- which(lut_filt$construct == "PRNP173" & lut_filt$MOI == d)
  ref_idx <- which(lut_filt$construct == "PRNP183" & lut_filt$MOI == d)
  prnp_fc[di] <- log2(max(mean(count_mat[prnp_id, act_idx]), 0.5) /
                       max(mean(count_mat[prnp_id, ref_idx]), 0.5))
}

# Fit PRNP EC50 via NLS on the observed FCs
logdoses <- log2(unique_mois + 1)
prnp_frac <- 2^prnp_fc  # fraction of baseline
prnp_nls <- nls(frac ~ 1 + emax / (1 + exp(-(logdose - logec50))),
                data = data.frame(logdose = logdoses, frac = prnp_frac),
                start = list(emax = -0.9, logec50 = 12),
                control = nls.control(maxiter = 200, warnOnly = TRUE))
prnp_logec50 <- coef(prnp_nls)["logec50"]

# Unit sigmoid template: sigmoid(logdose - PRNP_EC50), ranges [0, 1]
# 0 at low dose, 1 at high dose — each dose contributes proportionally
prnp_sigmoid <- 1 / (1 + exp(-(logdoses - prnp_logec50)))

cat(sprintf("PRNP EC50: %.0f MOI (log2 = %.2f)\n", 2^prnp_logec50 - 1, prnp_logec50))
cat(sprintf("Unit sigmoid template: %s\n",
            paste(sprintf("%.3f", prnp_sigmoid), collapse = ", ")))
cat(sprintf("Raw FC template:       %s\n",
            paste(sprintf("%.3f", prnp_fc), collapse = ", ")))

prnp_shape <- numeric(nrow(lut_filt))
for (i in seq_len(nrow(lut_filt))) {
  if (lut_filt$construct[i] == "PRNP173") {
    di <- which(unique_mois == lut_filt$MOI[i])
    prnp_shape[i] <- prnp_sigmoid[di]
  }
}

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  prnp_shape = prnp_shape,
  row.names = colnames(count_mat)
)

dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose + prnp_shape)
keep <- rowSums(counts(dds) >= 10) >= 6
dds <- dds[keep, ]

dds <- DESeq(dds, test = "LRT", reduced = ~ construct + dose, quiet = TRUE)
cat(sprintf("  Genes tested: %d\n", nrow(dds)))

# Shrink the prnp_shape coefficient (ashr works with LRT unlike apeglm)
cat("  Shrinking coefficients with ashr...\n")
coef_shrunk <- lfcShrink(dds, coef = "prnp_shape", type = "ashr", quiet = TRUE)

# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: Jonckheere-Terpstra monotone trend test (active construct)
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Stage 2: Monotone trend test ──\n")

# Jonckheere-Terpstra test for decreasing trend across ordered dose groups.
# JT statistic = sum of Mann-Whitney U_{ij} for all i < j (ordered groups).
# One-sided test: H1 = monotone decrease (low dose > high dose).

norm_counts_full <- counts(dds, normalized = TRUE)
act_samples <- which(lut_filt$construct == "PRNP173")
act_doses <- lut_filt$MOI[act_samples]
dose_order <- sort(unique(act_doses))  # increasing dose
n_dose <- length(dose_order)
dose_groups_idx <- lapply(dose_order, function(d) which(act_doses == d))

jonckheere_test <- function(y) {
  # y = normalized counts for active construct samples
  # Groups ordered by increasing dose; test for decreasing expression
  # Count pairs where observation in lower dose > observation in higher dose
  J <- 0
  N <- length(y)
  for (i in 1:(n_dose - 1)) {
    for (j in (i + 1):n_dose) {
      for (a in dose_groups_idx[[i]]) {
        for (b in dose_groups_idx[[j]]) {
          if (y[a] > y[b]) J <- J + 1
          else if (y[a] == y[b]) J <- J + 0.5
        }
      }
    }
  }
  # Under H0: E[J] and Var[J]
  nk <- sapply(dose_groups_idx, length)
  N_total <- sum(nk)
  E_J <- (N_total^2 - sum(nk^2)) / 4
  # Variance (no ties approximation)
  Var_J <- (N_total^2 * (2 * N_total + 3) - sum(nk^2 * (2 * nk + 3))) / 72
  if (Var_J <= 0) return(1)
  z <- (J - E_J) / sqrt(Var_J)
  # Return z-score; caller decides direction
  z
}

gene_ids_tested <- rownames(norm_counts_full)
n_tested <- length(gene_ids_tested)
jt_z <- rep(0, n_tested)
names(jt_z) <- gene_ids_tested

cat(sprintf("  Running JT test on %d genes across %d dose levels...\n",
            n_tested, n_dose))
t0 <- proc.time()["elapsed"]

for (gi in seq_len(n_tested)) {
  y <- norm_counts_full[gi, act_samples]
  if (max(y) < 1) next
  jt_z[gi] <- jonckheere_test(y)
}

elapsed <- proc.time()["elapsed"] - t0
cat(sprintf("  JT test done in %.1f seconds\n", elapsed))

# One-sided p-values: decreasing (large J → large z) and increasing (small J → small z)
jt_pvals_dec <- pnorm(jt_z, lower.tail = FALSE)  # H1: expression decreases with dose
jt_pvals_inc <- pnorm(jt_z, lower.tail = TRUE)    # H1: expression increases with dose

jt_fdr_dec <- p.adjust(jt_pvals_dec, method = "BH")
jt_fdr_inc <- p.adjust(jt_pvals_inc, method = "BH")

cat(sprintf("  Monotone decrease JT FDR < 0.05: %d genes\n", sum(jt_fdr_dec < 0.05)))
cat(sprintf("  Monotone increase JT FDR < 0.05: %d genes\n", sum(jt_fdr_inc < 0.05)))

# ══════════════════════════════════════════════════════════════════════════════
# Stage 3: Results table
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Stage 3: Results ──\n")

coef_res <- results(dds, name = "prnp_shape")
coefs_mle <- coef_res$log2FoldChange
coefs_mle[is.na(coefs_mle)] <- 0
coefs <- coef_shrunk$log2FoldChange
coefs[is.na(coefs)] <- 0

# Build results table
res_all <- tibble(
  gene_id = rownames(coef_res),
  gene = ifelse(is.na(gene_display[gene_id]), gene_id, gene_display[gene_id]),
  coef_mle = coefs_mle,
  coef = coefs,
  pvalue = coef_res$pvalue,
  fdr = coef_res$padj,
  jt_pval_dec = jt_pvals_dec[rownames(coef_res)],
  jt_fdr_dec = jt_fdr_dec[rownames(coef_res)],
  jt_pval_inc = jt_pvals_inc[rownames(coef_res)],
  jt_fdr_inc = jt_fdr_inc[rownames(coef_res)]
) %>%
  arrange(pvalue)

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

# ── Primary off-targets: knockdown ────────────────────────────────────────────
# With unit sigmoid template (0→1), knockdown genes get NEGATIVE coef
# (more sigmoid = less expression). Flip sign for display: show |coef|.

primary <- res_all %>%
  filter(coef < 0, !is.na(fdr)) %>%
  arrange(pvalue)

cat("\n")
cat(strrep("=", 120), "\n")
cat("PRIMARY OFF-TARGETS (knockdown, coef > 0)\n")
cat(sprintf("%-5s %-15s %8s %8s %12s %10s %10s %10s %4s\n",
            "Rank", "Gene", "MLE", "shrunk", "pvalue", "FDR", "JT pval", "JT FDR", "TP"))
cat(strrep("-", 120), "\n")

for (i in 1:min(50, nrow(primary))) {
  r <- primary[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %8.4f %8.4f %12.2e %10.2e %10.2e %10.2e %4s\n",
              i, r$gene, r$coef_mle, r$coef, r$pvalue, r$fdr,
              r$jt_pval_dec, r$jt_fdr_dec, tp))
}

# ── Secondary off-targets: upregulation (coef < 0, monotone increase) ────────

# Secondary: upregulation = positive coef with unit sigmoid template
secondary <- res_all %>%
  filter(coef > 0, !is.na(fdr)) %>%
  arrange(pvalue)

cat("\n")
cat(strrep("=", 120), "\n")
cat("SECONDARY OFF-TARGETS (upregulation, coef < 0)\n")
cat(sprintf("%-5s %-15s %8s %8s %12s %10s %10s %10s\n",
            "Rank", "Gene", "MLE", "shrunk", "pvalue", "FDR", "JT pval", "JT FDR"))
cat(strrep("-", 120), "\n")

for (i in 1:min(30, nrow(secondary))) {
  r <- secondary[i, ]
  cat(sprintf("%-5d %-15s %8.4f %8.4f %12.2e %10.2e %10.2e %10.2e\n",
              i, r$gene, r$coef_mle, r$coef, r$pvalue, r$fdr,
              r$jt_pval_inc, r$jt_fdr_inc))
}

cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- res_all %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  rank <- which(primary$gene == gene)[1]
  cat(sprintf("  %-10s MLE=%.4f shrunk=%.4f FDR=%.2e JT_FDR_dec=%.2e rank=%d\n",
              gene, r$coef_mle[1], r$coef[1], r$fdr[1], r$jt_fdr_dec[1], rank))
}

# ══════════════════════════════════════════════════════════════════════════════
# Stage 3: Mixed-effects 3PL on confirmed hits (excluding PRNP)
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Stage 3: Hit selection ──\n")

# Primary CHARM hits (knockdown):
#   - Template test FDR < 0.05
#   - Shrunk coefficient > 0.1 (biologically meaningful effect size)
#   - JT monotone decrease FDR < 0.05 (dose-response shape is real)
# Exclude PRNP itself since it defines the template
charm_hits <- res_all %>%
  filter(fdr < 0.05, coef < -0.1, jt_fdr_dec < 0.05, gene != "PRNP") %>%
  pull(gene)

# Secondary off-targets (upregulation):
#   - Template test FDR < 0.05
#   - Shrunk coefficient < -0.05
#   - JT monotone increase FDR < 0.05
secondary_hits <- res_all %>%
  filter(fdr < 0.05, coef > 0.05, jt_fdr_inc < 0.05) %>%
  pull(gene)

n_fdr_pos <- sum(res_all$fdr < 0.05 & res_all$coef < -0.1 & res_all$gene != "PRNP", na.rm = TRUE)
n_fdr_neg <- sum(res_all$fdr < 0.05 & res_all$coef > 0.05, na.rm = TRUE)
cat(sprintf("  Primary (knockdown): FDR<0.05 + coef>0.1: %d → + JT dec FDR<0.05: %d\n",
            n_fdr_pos, length(charm_hits)))
cat(sprintf("  Secondary (upregulation): FDR<0.05 + coef<-0.05: %d → + JT inc FDR<0.05: %d\n",
            n_fdr_neg, length(secondary_hits)))

# ══════════════════════════════════════════════════════════════════════════════
# Stage 4: Per-gene NLS 3PL sigmoid fits
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Stage 4: NLS 3PL sigmoid fits ──\n")

lut_173 <- lut_filt %>% filter(construct == "PRNP173")
lut_183 <- lut_filt %>% filter(construct == "PRNP183")
idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")
norm_counts <- counts(dds, normalized = TRUE)

# 3PL: frac = 1 + emax / (1 + exp(-(logdose - logec50)))
fit_nls_3pl <- function(logdose, frac, start_emax = -0.5, start_logec50 = 13) {
  df <- data.frame(logdose = logdose, frac = frac)
  tryCatch({
    nls(frac ~ 1 + emax / (1 + exp(-(logdose - logec50))),
        data = df,
        start = list(emax = start_emax, logec50 = start_logec50),
        control = nls.control(maxiter = 200, warnOnly = TRUE))
  }, error = function(e) NULL)
}

# Compute dose-level means (reference-normalized) per gene
all_hits <- c("PRNP", charm_hits, secondary_hits)

gene_est <- tibble()
for (gene in all_hits) {
  gid <- res_all %>% filter(gene == !!gene) %>% pull(gene_id) %>% `[`(1)
  if (!(gid %in% rownames(norm_counts))) next

  # Reference-normalized dose means
  dose_means <- sapply(sort(unique(lut_173$MOI)), function(d) {
    act_idx <- idx_173[lut_173$MOI == d]
    ref_idx <- idx_183[lut_183$MOI == d]
    act_mean <- mean(norm_counts[gid, act_idx])
    ref_mean <- max(mean(norm_counts[gid, ref_idx]), 0.5)
    act_mean / ref_mean
  })
  baseline <- dose_means[1]
  frac_norm <- dose_means / baseline

  # Raw active dose means
  act_means <- sapply(sort(unique(lut_173$MOI)), function(d) {
    mean(norm_counts[gid, idx_173[lut_173$MOI == d]])
  })
  frac_act <- act_means / act_means[1]

  logdoses <- log2(sort(unique(lut_173$MOI)) + 1)

  # Direction-appropriate starting values
  shrunk <- res_all %>% filter(gene == !!gene) %>% pull(coef) %>% `[`(1)
  start_e <- ifelse(shrunk >= 0, -0.5, 0.5)

  fit_norm <- fit_nls_3pl(logdoses, frac_norm, start_emax = start_e)
  fit_act <- fit_nls_3pl(logdoses, frac_act, start_emax = start_e)

  co_norm <- if (!is.null(fit_norm)) coef(fit_norm) else c(emax = NA, logec50 = NA)
  co_act <- if (!is.null(fit_act)) coef(fit_act) else c(emax = NA, logec50 = NA)

  gene_est <- bind_rows(gene_est, tibble(
    gene = gene,
    coef = shrunk,
    type = ifelse(shrunk >= 0, "primary", "secondary"),
    emax_norm = co_norm["emax"],
    logec50_norm = co_norm["logec50"],
    ec50_moi_norm = 2^co_norm["logec50"] - 1,
    pct_kd_norm = (1 - (1 + co_norm["emax"])) * 100,
    emax_act = co_act["emax"],
    logec50_act = co_act["logec50"],
    ec50_moi_act = 2^co_act["logec50"] - 1,
    pct_kd_act = (1 - (1 + co_act["emax"])) * 100
  ))
}

# ── Compute KD at PRNP EC50 ───────────────────────────────────────────────────
# At the therapeutic dose (PRNP EC50), what is each off-target's knockdown?
# sigmoid: frac = 1 + emax / (1 + exp(-(logdose - logec50)))
# KD = -emax / (1 + exp(-(logdose_prnp_ec50 - logec50_gene)))

prnp_row <- gene_est %>% filter(gene == "PRNP")
prnp_logec50 <- prnp_row$logec50_norm
prnp_ec50_moi <- 2^prnp_logec50 - 1

sigmoid_at <- function(emax, logec50, logdose) {
  1 + emax / (1 + exp(-(logdose - logec50)))
}

gene_est <- gene_est %>%
  mutate(
    # Fraction of baseline at PRNP EC50 (ref-normalized)
    frac_at_prnp_ec50 = sigmoid_at(emax_norm, logec50_norm, prnp_logec50),
    # % KD at PRNP EC50
    pct_kd_at_prnp_ec50 = (1 - frac_at_prnp_ec50) * 100
  )

cat(sprintf("\nPRNP EC50 (ref-normalized): %.0f MOI (log2 = %.2f)\n",
            prnp_ec50_moi, prnp_logec50))
cat(sprintf("PRNP KD at its own EC50: %.1f%% (by definition ≈50%%)\n",
            gene_est %>% filter(gene == "PRNP") %>% pull(pct_kd_at_prnp_ec50)))

# Display primary hits
primary_est <- gene_est %>% filter(type == "primary") %>% arrange(emax_norm)

cat("\n── Primary off-targets (NLS per-gene fits) ──\n")
cat(sprintf("%-15s %8s %10s %8s %12s %4s\n",
            "Gene", "emax", "EC50 (MOI)", "max KD",
            "KD@PRNP_EC50", "TP"))
cat(strrep("-", 70), "\n")

for (i in 1:nrow(primary_est)) {
  r <- primary_est[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-15s %8.3f %10.0f %7.1f%% %11.1f%% %4s\n",
              r$gene, r$emax_norm, r$ec50_moi_norm, r$pct_kd_norm,
              r$pct_kd_at_prnp_ec50, tp))
}

# Summary stats
offtarget_primary <- primary_est %>% filter(gene != "PRNP")
cat(sprintf("\n── Off-target KD at PRNP EC50 (%.0f MOI) ──\n", prnp_ec50_moi))
cat(sprintf("  PRNP:       %5.1f%% KD (by definition ≈50%%)\n",
            primary_est %>% filter(gene == "PRNP") %>% pull(pct_kd_at_prnp_ec50)))
cat(sprintf("  Off-target median: %5.1f%% KD\n", median(offtarget_primary$pct_kd_at_prnp_ec50, na.rm = TRUE)))
cat(sprintf("  Off-target max:    %5.1f%% KD (%s)\n",
            max(offtarget_primary$pct_kd_at_prnp_ec50, na.rm = TRUE),
            offtarget_primary$gene[which.max(offtarget_primary$pct_kd_at_prnp_ec50)]))
cat(sprintf("  Off-target mean:   %5.1f%% KD\n", mean(offtarget_primary$pct_kd_at_prnp_ec50, na.rm = TRUE)))
cat(sprintf("  Genes with >10%% KD at PRNP EC50: %d / %d\n",
            sum(offtarget_primary$pct_kd_at_prnp_ec50 > 10, na.rm = TRUE),
            nrow(offtarget_primary)))
cat(sprintf("  Genes with >20%% KD at PRNP EC50: %d / %d\n",
            sum(offtarget_primary$pct_kd_at_prnp_ec50 > 20, na.rm = TRUE),
            nrow(offtarget_primary)))

# Display secondary hits
secondary_est <- gene_est %>% filter(type == "secondary") %>% arrange(desc(emax_norm))

if (nrow(secondary_est) > 0) {
  cat("\n── Secondary off-targets (upregulation, NLS per-gene fits) ──\n")
  cat(sprintf("%-15s %8s %8s %10s %8s %8s %10s %8s\n",
              "Gene", "emax_n", "EC50_n", "MOI_n", "pct_n",
              "emax_r", "EC50_r", "pct_r"))
  cat(strrep("-", 100), "\n")

  for (i in 1:nrow(secondary_est)) {
    r <- secondary_est[i, ]
    cat(sprintf("%-15s %8.3f %8.2f %10.0f %7.1f%% %8.3f %10.0f %7.1f%%\n",
                r$gene, r$emax_norm, r$logec50_norm, r$ec50_moi_norm, r$pct_kd_norm,
                r$emax_act, r$ec50_moi_act, r$pct_kd_act))
  }
}

cat("\n── Final Summary ──\n")
cat(sprintf("Stage 1: %d genes tested, %d at FDR<0.05\n",
            nrow(res_all), sum(res_all$fdr < 0.05, na.rm = TRUE)))
cat(sprintf("Stage 2: %d monotone decrease, %d monotone increase (JT FDR<0.05)\n",
            sum(res_all$jt_fdr_dec < 0.05, na.rm = TRUE),
            sum(res_all$jt_fdr_inc < 0.05, na.rm = TRUE)))
cat(sprintf("Stage 3: %d primary hits (knockdown), %d secondary hits (upregulation)\n",
            length(charm_hits), length(secondary_hits)))
cat(sprintf("Stage 4: NLS 3PL fits on %d genes\n", nrow(gene_est)))
