#!/usr/bin/env Rscript
# Fit characteristic curves to each NMF factor.
# For each factor, use gene loadings as weights to fit:
#   1. NLS 3PL sigmoid (hill=1)
#   2. GAM smooth spline
# On the reference-normalized (173/183) fold changes.

suppressMessages({library(DESeq2); library(tidyverse); library(NMF); library(mgcv)})

# ── Load + VST + NMF (rerun from unsupervised_nmf.R) ─────────────────────────

data_dir <- file.path(dirname(getwd()), "u19_rnaseq", "data")

lut <- read_csv(file.path(data_dir, "20260307_LUTDan_SVG_PMJTDJ (1).csv"),
                show_col_types = FALSE) %>%
  mutate(num = as.integer(gsub("#", "", key))) %>%
  filter(num <= 108) %>%
  extract(Sample, into = c("celltype","construct","moi_str","batch","rep"),
          regex = "^([^_]+)_([^_]+)_([^_]+)_(B\\d+)_(R\\d+)$", remove = FALSE) %>%
  mutate(MOI = case_when(moi_str=="0k"~0, moi_str=="0.5k"~500,
                         TRUE~as.numeric(gsub("k","",moi_str))*1000)) %>%
  filter(construct %in% c("PRNP173","PRNP183"))

expr_raw <- read_tsv(file.path(data_dir, "PMJTDJ_results",
                               "PMJTDJ-expression-matrix.tsv"), show_col_types=FALSE)
count_cols <- grep("_count$", names(expr_raw), value=TRUE)
sample_nums <- as.integer(gsub("PMJTDJ_(\\d+)_count","\\1",count_cols))
col_map <- setNames(count_cols, as.character(sample_nums))
valid_nums <- intersect(sample_nums, lut$num)
lut_filt <- lut %>% filter(num %in% valid_nums) %>% arrange(num)

count_mat <- as.matrix(expr_raw[, col_map[as.character(lut_filt$num)]])
rownames(count_mat) <- expr_raw$gene_id
colnames(count_mat) <- paste0("S", 1:ncol(count_mat))
storage.mode(count_mat) <- "integer"
gene_display <- setNames(expr_raw$gene_name, expr_raw$gene_id)

col_data <- data.frame(construct=factor(lut_filt$construct, levels=c("PRNP183","PRNP173")),
                       dose=factor(lut_filt$MOI), row.names=colnames(count_mat))
dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose)
dds <- estimateSizeFactors(dds)
nc_raw <- counts(dds, normalized=TRUE)
keep <- rowSums(nc_raw >= 10) >= 12
dds <- dds[keep, ]
vsd <- varianceStabilizingTransformation(dds, blind=FALSE)
nc <- assay(vsd)

unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)
idx_173 <- which(lut_filt$construct=="PRNP173")
idx_183 <- which(lut_filt$construct=="PRNP183")
lut_173 <- lut_filt[idx_173,]; lut_183 <- lut_filt[idx_183,]
base_173 <- pmax(rowMeans(nc[,idx_173[lut_173$MOI==0],drop=FALSE]),0.5)
base_183 <- pmax(rowMeans(nc[,idx_183[lut_183$MOI==0],drop=FALSE]),0.5)

fc_173 <- fc_183 <- matrix(0, nrow(nc), n_doses)
rownames(fc_173) <- rownames(fc_183) <- rownames(nc)
for(di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  fc_173[,di] <- log2(pmax(rowMeans(nc[,idx_173[lut_173$MOI==d],drop=FALSE]),0.5)/base_173)
  fc_183[,di] <- log2(pmax(rowMeans(nc[,idx_183[lut_183$MOI==d],drop=FALSE]),0.5)/base_183)
}

use_doses <- 2:n_doses
nmf_mat <- cbind(pmax(fc_173[,use_doses],0), pmax(-fc_173[,use_doses],0),
                 pmax(fc_183[,use_doses],0), pmax(-fc_183[,use_doses],0))
rownames(nmf_mat) <- rownames(nc)
row_max <- apply(nmf_mat, 1, max)
nmf_keep <- row_max > 0.1
nmf_mat <- nmf_mat[nmf_keep, ]

set.seed(42)
res <- nmf(nmf_mat, rank=4, method="brunet", nrun=10, seed=42)
W <- basis(res)

cat(sprintf("NMF: %d genes × 4 factors\n", nrow(W)))

# ── For each factor, fit weighted curves ──────────────────────────────────────

# Reference-normalized FC per sample (not averaged per dose)
# For curve fitting, we need per-sample data with gene weights

logdose_vec <- log2(unique_mois + 1)

factor_names <- c("F1 (173-UP)", "F2 (CHARM)", "F3 (183-DOWN)", "F4 (183-UP)")

for (k in 1:4) {
  cat(sprintf("\n%s\n%s\n", strrep("=", 80), factor_names[k]))
  cat(strrep("=", 80), "\n")

  weights <- W[, k]
  gene_ids <- rownames(W)

  # Build weighted dataset: for each gene, ref-normalized FC at each dose
  # Weight = gene's loading on this factor
  fit_data <- tibble()

  for (gi in seq_along(gene_ids)) {
    gid <- gene_ids[gi]
    w <- weights[gi]
    if (w < 0.01) next  # skip near-zero loadings

    row_idx <- which(rownames(nc) == gid)

    # Per-sample ref-normalized log ratio for PRNP173
    for (i in seq_along(idx_173)) {
      si <- idx_173[i]
      d <- lut_173$MOI[i]
      logdose <- log2(d + 1)

      # Reference: mean of 183 at same dose
      ref_idx_d <- idx_183[lut_183$MOI == d]
      ref_mean <- mean(nc[row_idx, ref_idx_d])
      log_ratio <- nc[row_idx, si] - ref_mean  # VST difference ≈ log2 FC

      fit_data <- bind_rows(fit_data, tibble(
        gene = gid,
        logdose = logdose,
        log_ratio = log_ratio,
        weight = w
      ))
    }
  }

  n_genes_used <- length(unique(fit_data$gene))
  cat(sprintf("Genes with weight > 0.01: %d\n", n_genes_used))
  cat(sprintf("Total observations: %d\n", nrow(fit_data)))

  # ── Weighted dose-level means ──
  cat("\nWeighted dose-level means:\n")
  dose_means <- fit_data %>%
    group_by(logdose) %>%
    summarise(
      mean_lr = weighted.mean(log_ratio, weight),
      sd_lr = sqrt(sum(weight * (log_ratio - weighted.mean(log_ratio, weight))^2) / sum(weight)),
      n = n(),
      .groups = "drop"
    ) %>%
    mutate(MOI = round(2^logdose - 1))

  for (i in 1:nrow(dose_means)) {
    r <- dose_means[i, ]
    cat(sprintf("  MOI %6d (log2=%.1f): mean=%.4f sd=%.4f\n",
                r$MOI, r$logdose, r$mean_lr, r$sd_lr))
  }

  # ── NLS 3PL sigmoid (weighted) ──
  cat("\n── NLS 3PL sigmoid (weighted) ──\n")

  nls_fit <- tryCatch(
    nls(log_ratio ~ offset + emax / (1 + exp(-(logdose - logec50))),
        data = fit_data,
        weights = fit_data$weight,
        start = list(offset = 0, emax = -0.2, logec50 = median(fit_data$logdose)),
        control = nls.control(maxiter = 200, warnOnly = TRUE)),
    error = function(e) {
      cat(sprintf("  Default failed: %s\n  Trying port...\n", e$message))
      tryCatch(
        nls(log_ratio ~ offset + emax / (1 + exp(-(logdose - logec50))),
            data = fit_data,
            weights = fit_data$weight,
            start = list(offset = 0, emax = -0.2, logec50 = median(fit_data$logdose)),
            lower = c(offset=-2, emax=-5, logec50=0),
            upper = c(offset=2, emax=5, logec50=20),
            algorithm = "port",
            control = nls.control(maxiter = 200, warnOnly = TRUE)),
        error = function(e2) NULL)
    }
  )

  if (!is.null(nls_fit)) {
    params <- coef(nls_fit)
    rss <- sum(fit_data$weight * residuals(nls_fit)^2)
    tss <- sum(fit_data$weight * (fit_data$log_ratio - weighted.mean(fit_data$log_ratio, fit_data$weight))^2)
    r2 <- 1 - rss/tss

    cat(sprintf("  offset:  %.4f\n", params["offset"]))
    cat(sprintf("  emax:    %.4f\n", params["emax"]))
    cat(sprintf("  logEC50: %.2f (EC50 ≈ %.0f MOI)\n",
                params["logec50"], 2^params["logec50"] - 1))
    cat(sprintf("  R²:      %.4f\n", r2))

    # Predicted curve
    cat("\n  Predicted sigmoid:\n")
    for (i in 1:nrow(dose_means)) {
      ld <- dose_means$logdose[i]
      pred <- params["offset"] + params["emax"] / (1 + exp(-(ld - params["logec50"])))
      cat(sprintf("    MOI %6d: observed=%.4f predicted=%.4f\n",
                  dose_means$MOI[i], dose_means$mean_lr[i], pred))
    }
  } else {
    cat("  NLS FAILED\n")
  }

  # ── GAM (weighted) ──
  cat("\n── GAM smooth (weighted) ──\n")

  gam_fit <- tryCatch(
    gam(log_ratio ~ s(logdose, k=5, bs="cr"),
        data = fit_data,
        weights = fit_data$weight,
        method = "REML"),
    error = function(e) NULL
  )

  if (!is.null(gam_fit)) {
    rss_gam <- sum(fit_data$weight * residuals(gam_fit)^2)
    tss <- sum(fit_data$weight * (fit_data$log_ratio - weighted.mean(fit_data$log_ratio, fit_data$weight))^2)
    r2_gam <- 1 - rss_gam/tss

    cat(sprintf("  edf:  %.2f\n", sum(gam_fit$edf)))
    cat(sprintf("  R²:   %.4f\n", r2_gam))

    cat("\n  Predicted GAM:\n")
    for (i in 1:nrow(dose_means)) {
      ld <- dose_means$logdose[i]
      pred <- predict(gam_fit, newdata = data.frame(logdose = ld))
      cat(sprintf("    MOI %6d: observed=%.4f predicted=%.4f\n",
                  dose_means$MOI[i], dose_means$mean_lr[i], pred))
    }
  } else {
    cat("  GAM FAILED\n")
  }

  # ── Compare NLS vs GAM ──
  if (!is.null(nls_fit) && !is.null(gam_fit)) {
    cat(sprintf("\n  NLS R² = %.4f vs GAM R² = %.4f → %s\n",
                r2, r2_gam,
                ifelse(abs(r2 - r2_gam) < 0.01, "EQUIVALENT (sigmoid adequate)",
                       ifelse(r2_gam > r2, "GAM better (non-sigmoidal)",
                              "NLS better (unlikely)"))))
  }
}
