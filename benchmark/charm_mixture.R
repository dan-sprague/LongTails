#!/usr/bin/env Rscript
# Three-class spike-and-slab: null / CHARM / toxicity
#
# Known shapes (fixed):
#   f_PRNP: sigmoid(h1 * (logdose - e1))  from PRNP
#   f_tox:  sigmoid(h2 * (logdose - e2))  from 183-significant genes
#
# Per gene: classify by which shape fits better (profile likelihood)

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))
suppressMessages(library(MASS))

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

# Size factors & dispersions via DESeq2 (full design)
unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)
logdoses <- log2(unique_mois + 1)

prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  row.names = colnames(count_mat)
)

dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose)
keep <- rowSums(counts(dds) >= 10) >= 6
dds <- dds[keep, ]
dds <- estimateSizeFactors(dds)
dds <- estimateDispersions(dds, quiet = TRUE)

sf <- sizeFactors(dds)
dispersions <- mcols(dds)$dispersion
nc <- counts(dds, normalized = TRUE)
gene_ids <- rownames(dds)
n_genes <- length(gene_ids)

idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")

cat(sprintf("Genes: %d, Samples: %d\n", n_genes, ncol(dds)))

# ══════════════════════════════════════════════════════════════════════════════
# Learn the two shapes
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Learning CHARM shape from PRNP ──\n")

# PRNP reference-normalized dose profile
prnp_frac <- numeric(n_doses)
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act <- nc[prnp_id, idx_173[lut_filt$MOI[idx_173] == d]]
  ref <- nc[prnp_id, idx_183[lut_filt$MOI[idx_183] == d]]
  prnp_frac[di] <- mean(act) / max(mean(ref), 0.5)
}
prnp_frac <- prnp_frac / prnp_frac[1]  # normalize to baseline

# Fit NLS sigmoid to PRNP
prnp_nls <- nls(frac ~ 1 + emax / (1 + exp(-(logdose - logec50))),
                data = data.frame(logdose = logdoses, frac = prnp_frac),
                start = list(emax = -0.9, logec50 = 12),
                control = nls.control(maxiter = 200, warnOnly = TRUE))
prnp_ec50 <- coef(prnp_nls)["logec50"]
prnp_emax <- coef(prnp_nls)["emax"]

# CHARM sigmoid shape (Hill = 1, fixed EC50 from PRNP)
f_charm <- function(logdose) 1 / (1 + exp(-(logdose - prnp_ec50)))

cat(sprintf("  PRNP EC50: %.0f MOI (log2 = %.2f), emax = %.3f\n",
            2^prnp_ec50 - 1, prnp_ec50, prnp_emax))
cat(sprintf("  f_charm at doses: %s\n",
            paste(sprintf("%.3f", f_charm(logdoses)), collapse = ", ")))

cat("\n── Learning toxicity shape from 183 ──\n")

# DESeq2 on 183 only: LRT across all doses
count_183 <- counts(dds)[, idx_183]
colnames(count_183) <- paste0("R", seq_len(ncol(count_183)))
lut_183 <- lut_filt[idx_183, ]
cd_183 <- data.frame(dose = factor(lut_183$MOI), row.names = colnames(count_183))

dds_183 <- DESeqDataSetFromMatrix(count_183, cd_183, ~ dose)
dds_183 <- estimateSizeFactors(dds_183)
dds_183 <- DESeq(dds_183, test = "LRT", reduced = ~ 1, quiet = TRUE)
res_183 <- results(dds_183)
nc_183 <- counts(dds_183, normalized = TRUE)

sig_183 <- which(res_183$padj < 0.05)
cat(sprintf("  183 dose-responsive genes (FDR<0.05): %d\n", length(sig_183)))

# Get absolute dose profiles of 183-significant genes
tox_profiles <- matrix(0, nrow = length(sig_183), ncol = n_doses)
for (gi in seq_along(sig_183)) {
  gid <- rownames(res_183)[sig_183[gi]]
  baseline <- max(mean(nc_183[gid, lut_183$MOI == 0]), 0.5)
  for (di in seq_along(unique_mois)) {
    tox_profiles[gi, di] <- mean(nc_183[gid, lut_183$MOI == unique_mois[di]]) / baseline
  }
}

# Fit NLS sigmoid to the MEAN absolute deviation from 1
mean_abs_dev <- colMeans(abs(log2(pmax(tox_profiles, 0.01))))

tox_nls <- tryCatch(
  nls(y ~ emax / (1 + exp(-hill * (logdose - logec50))),
      data = data.frame(logdose = logdoses, y = mean_abs_dev),
      start = list(emax = 0.5, logec50 = 16, hill = 2),
      control = nls.control(maxiter = 500, warnOnly = TRUE)),
  error = function(e) NULL)

if (!is.null(tox_nls)) {
  tox_ec50 <- coef(tox_nls)["logec50"]
  tox_hill <- coef(tox_nls)["hill"]
  cat(sprintf("  Tox NLS: EC50 = %.0f MOI (log2 = %.2f), Hill = %.2f\n",
              2^tox_ec50 - 1, tox_ec50, tox_hill))
} else {
  # Fallback: fixed values from biology
  tox_ec50 <- log2(64000 + 1)
  tox_hill <- 3.0
  cat(sprintf("  Tox NLS failed, using defaults: EC50 = 64k, Hill = 3\n"))
}

f_tox <- function(logdose) 1 / (1 + exp(-tox_hill * (logdose - tox_ec50)))

cat(sprintf("  f_tox at doses: %s\n",
            paste(sprintf("%.3f", f_tox(logdoses)), collapse = ", ")))
cat(sprintf("  Cor(f_charm, f_tox): %.3f\n", cor(f_charm(logdoses), f_tox(logdoses))))
cat(sprintf("  Mean |log2 dev| at doses: %s\n",
            paste(sprintf("%.3f", mean_abs_dev), collapse = ", ")))

# ══════════════════════════════════════════════════════════════════════════════
# Three-class mixture: null / charm / tox
# ══════════════════════════════════════════════════════════════════════════════

cat("\n── Fitting three-class mixture ──\n")

# NB log-likelihood for one gene given a shape and effect size
nb_ll <- function(counts_vec, sf_vec, alpha, log_base, beta, shape_vec) {
  theta <- 1 / alpha
  ll <- 0
  for (i in seq_along(counts_vec)) {
    mu <- max(exp(log_base + beta * shape_vec[i]) * sf_vec[i], 1e-10)
    ll <- ll + dnbinom(round(counts_vec[i]), size = theta, mu = mu, log = TRUE)
  }
  ll
}

# Profile likelihood: optimize over (log_base, beta) for a given shape
profile_ll <- function(counts_vec, sf_vec, alpha, shape_vec) {
  # Grid search over beta, analytical intercept
  mean_count <- max(mean(counts_vec / sf_vec), 0.1)
  log_base_init <- log(mean_count)

  best_ll <- -Inf
  best_beta <- 0
  best_base <- log_base_init

  for (beta in seq(-3, 0.5, by = 0.1)) {
    # Quick intercept optimization
    for (lb in seq(log_base_init - 1, log_base_init + 1, by = 0.2)) {
      ll <- nb_ll(counts_vec, sf_vec, alpha, lb, beta, shape_vec)
      if (ll > best_ll) {
        best_ll <- ll
        best_beta <- beta
        best_base <- lb
      }
    }
  }

  # Refine with finer grid around best
  for (beta in seq(best_beta - 0.15, best_beta + 0.15, by = 0.02)) {
    for (lb in seq(best_base - 0.3, best_base + 0.3, by = 0.05)) {
      ll <- nb_ll(counts_vec, sf_vec, alpha, lb, beta, shape_vec)
      if (ll > best_ll) {
        best_ll <- ll
        best_beta <- beta
        best_base <- lb
      }
    }
  }

  list(ll = best_ll, beta = best_beta, log_base = best_base)
}

# Null: flat (beta = 0, only intercept)
null_ll <- function(counts_vec, sf_vec, alpha) {
  mean_count <- max(mean(counts_vec / sf_vec), 0.1)
  theta <- 1 / alpha
  best_ll <- -Inf
  for (lb in seq(log(mean_count) - 1, log(mean_count) + 1, by = 0.05)) {
    ll <- 0
    for (i in seq_along(counts_vec)) {
      mu <- max(exp(lb) * sf_vec[i], 1e-10)
      ll <- ll + dnbinom(round(counts_vec[i]), size = theta, mu = mu, log = TRUE)
    }
    if (ll > best_ll) best_ll <- ll
  }
  best_ll
}

# Precompute shape vectors for active samples
charm_shape <- f_charm(log2(lut_filt$MOI[idx_173] + 1))
tox_shape <- f_tox(log2(lut_filt$MOI[idx_173] + 1))
sf_173 <- sf[idx_173]

# EM
n_em <- 5
pi_null <- 0.95
pi_charm <- 0.025
pi_tox <- 0.025

pip_charm <- numeric(n_genes)
pip_tox <- numeric(n_genes)
pip_null <- numeric(n_genes)
beta_charm <- numeric(n_genes)
beta_tox <- numeric(n_genes)
ll_null_vec <- numeric(n_genes)
ll_charm_vec <- numeric(n_genes)
ll_tox_vec <- numeric(n_genes)

t0 <- proc.time()["elapsed"]

for (em in 1:n_em) {
  cat(sprintf("  EM iteration %d (π_null=%.3f, π_charm=%.3f, π_tox=%.3f)\n",
              em, pi_null, pi_charm, pi_tox))

  for (gi in seq_len(n_genes)) {
    gid <- gene_ids[gi]
    counts_173 <- as.numeric(count_mat[gid, idx_173])
    alpha_g <- dispersions[gi]

    if (max(counts_173) < 5) {
      pip_null[gi] <- 1; pip_charm[gi] <- 0; pip_tox[gi] <- 0
      next
    }

    # Null
    if (em == 1 || ll_null_vec[gi] == 0) {
      ll_null_vec[gi] <- null_ll(counts_173, sf_173, alpha_g)
    }

    # CHARM
    res_c <- profile_ll(counts_173, sf_173, alpha_g, charm_shape)
    ll_charm_vec[gi] <- res_c$ll
    beta_charm[gi] <- res_c$beta

    # Tox
    res_t <- profile_ll(counts_173, sf_173, alpha_g, tox_shape)
    ll_tox_vec[gi] <- res_t$ll
    beta_tox[gi] <- res_t$beta

    # Posterior
    log_posts <- c(
      log(pi_null) + ll_null_vec[gi],
      log(pi_charm) + ll_charm_vec[gi],
      log(pi_tox) + ll_tox_vec[gi]
    )
    log_max <- max(log_posts)
    posts <- exp(log_posts - log_max)
    posts <- posts / sum(posts)

    pip_null[gi] <- posts[1]
    pip_charm[gi] <- posts[2]
    pip_tox[gi] <- posts[3]
  }

  # M-step
  pi_null <- mean(pip_null)
  pi_charm <- mean(pip_charm)
  pi_tox <- mean(pip_tox)
}

elapsed <- proc.time()["elapsed"] - t0
cat(sprintf("Done in %.0fs\n", elapsed))

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

results <- tibble(
  gene_id = gene_ids,
  gene = gene_display[gene_ids],
  pip_charm = pip_charm,
  pip_tox = pip_tox,
  pip_null = pip_null,
  beta_charm = beta_charm,
  beta_tox = beta_tox,
  ll_null = ll_null_vec,
  ll_charm = ll_charm_vec,
  ll_tox = ll_tox_vec
) %>%
  arrange(desc(pip_charm))

cat(sprintf("\nFinal: π_null=%.4f, π_charm=%.4f, π_tox=%.4f\n", pi_null, pi_charm, pi_tox))
cat(sprintf("PIP_charm > 0.5: %d genes\n", sum(pip_charm > 0.5)))
cat(sprintf("PIP_charm > 0.9: %d genes\n", sum(pip_charm > 0.9)))
cat(sprintf("PIP_tox > 0.5:   %d genes\n", sum(pip_tox > 0.5)))
cat(sprintf("PIP_tox > 0.9:   %d genes\n", sum(pip_tox > 0.9)))

cat(sprintf("\n%s\n", strrep("=", 120)))
cat("TOP CHARM CANDIDATES\n")
cat(sprintf("%-5s %-15s %8s %8s %8s %8s %8s %4s\n",
            "Rank", "Gene", "PIP_chrm", "PIP_tox", "PIP_null", "β_charm", "β_tox", "TP"))
cat(strrep("-", 120), "\n")

charm_top <- results %>% filter(pip_charm > pip_tox) %>% arrange(desc(pip_charm)) %>% head(50)
for (i in 1:nrow(charm_top)) {
  r <- charm_top[i, ]
  tp <- ifelse(r$gene %in% TPS, "***", "")
  cat(sprintf("%-5d %-15s %8.4f %8.4f %8.4f %8.3f %8.3f %4s\n",
              i, r$gene, r$pip_charm, r$pip_tox, r$pip_null,
              r$beta_charm, r$beta_tox, tp))
}

cat(sprintf("\n%s\n", strrep("=", 120)))
cat("TOP TOXICITY CANDIDATES\n")
cat(sprintf("%-5s %-15s %8s %8s %8s %8s %8s\n",
            "Rank", "Gene", "PIP_tox", "PIP_chrm", "PIP_null", "β_tox", "β_charm"))
cat(strrep("-", 120), "\n")

tox_top <- results %>% filter(pip_tox > pip_charm) %>% arrange(desc(pip_tox)) %>% head(30)
for (i in 1:nrow(tox_top)) {
  r <- tox_top[i, ]
  cat(sprintf("%-5d %-15s %8.4f %8.4f %8.4f %8.3f %8.3f\n",
              i, r$gene, r$pip_tox, r$pip_charm, r$pip_null,
              r$beta_tox, r$beta_charm))
}

cat("\nKNOWN TRUE POSITIVES:\n")
for (gene in TPS) {
  r <- results %>% filter(gene == !!gene)
  if (nrow(r) == 0) next
  cls <- ifelse(r$pip_charm[1] > 0.5, "CHARM",
                ifelse(r$pip_tox[1] > 0.5, "TOX", "null"))
  cat(sprintf("  %-10s  PIP_charm=%.4f  PIP_tox=%.4f  β_charm=%.3f  β_tox=%.3f  → %s\n",
              gene, r$pip_charm[1], r$pip_tox[1], r$beta_charm[1], r$beta_tox[1], cls))
}
