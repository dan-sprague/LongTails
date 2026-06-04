#!/usr/bin/env Rscript
# Simulation power sweep: GAM condition test vs DESeq2 Wald at 2, 3, and 6 doses.
#
# For each (emax, basemean) grid point, simulate NB dose-response data
# with known off-targets, run each method, measure sensitivity @ FPR < 0.1%.
#
# Methods:
#   2-dose Wald: DESeq2 Wald test, max dose vs control
#   3-dose Wald: DESeq2 Wald test, max dose vs control (3 dose levels)
#   6-dose GAM:  NB GAM with per-condition splines, LRT for condition divergence
#
# Two-construct design (like PRNP173 vs PRNP183):
#   Active (173): off-targets have sigmoid knockdown (CHARM)
#   Reference (183): all genes follow shared AAV response (no CHARM)

library(mgcv)
library(MASS)  # for rnegbin
suppressMessages(library(DESeq2))

set.seed(42)

# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

DOSES_MOI   <- c(0, 500, 2000, 8000, 32000, 128000)
LOG_DOSES   <- log2(DOSES_MOI + 1)
N_REPS      <- 6
N_BG        <- 500
N_OT        <- 6
N_GENES     <- N_BG + N_OT
N_SIMS      <- 20

OT_LOGEC50_MEAN <- log2(8001)
OT_LOGEC50_SD   <- 0.5
OT_HILL_LO      <- 0.8
OT_HILL_HI      <- 1.2

# AAV effect (shared between constructs)
AAV_LOGEC50  <- log2(50001)
AAV_HILL     <- 2.0
AAV_EMAX_SD  <- 0.3  # per-gene AAV emax ~ N(0, 0.3²), both directions

EMAX_GRID     <- c(0.20, 0.40, 0.60, 0.80, 0.90)
BASEMEAN_GRID <- c(10, 50, 100, 500, 1000)

DOSE_CONFIGS <- list(
  list(name = "2-dose Wald",  idx = c(1, 6)),
  list(name = "3-dose Wald",  idx = c(1, 4, 6)),
  list(name = "6-dose GAM",   idx = c(1, 2, 3, 4, 5, 6))
)

# ══════════════════════════════════════════════════════════════════════════════
# Simulate one dataset
# ══════════════════════════════════════════════════════════════════════════════

simulate_data <- function(dose_idx, emax_frac, fixed_basemean) {
  n_doses   <- length(dose_idx)
  n_samples <- n_doses * N_REPS
  ld        <- LOG_DOSES[dose_idx]
  ld_rep    <- rep(ld, each = N_REPS)

  # Size factors
  sf <- exp(rnorm(n_samples, 0, 0.1))
  sf <- sf / mean(sf)

  # Per-gene params
  basemeans   <- numeric(N_GENES)
  dispersions <- numeric(N_GENES)
  labels      <- rep(FALSE, N_GENES)

  # Off-targets
  ot_logec50 <- rnorm(N_OT, OT_LOGEC50_MEAN, OT_LOGEC50_SD)
  ot_hill    <- runif(N_OT, OT_HILL_LO, OT_HILL_HI)
  log_emax   <- log(1 - emax_frac)  # negative (knockdown)

  for (j in 1:N_OT) {
    basemeans[j]   <- fixed_basemean
    dispersions[j] <- 4 / max(fixed_basemean, 1) + 0.1
    labels[j]      <- TRUE
  }

  # Background
  for (j in (N_OT + 1):N_GENES) {
    bm <- 10^(1 + 2 * runif(1))  # 10 to 1000
    basemeans[j]   <- bm
    dispersions[j] <- 4 / max(bm, 1) + 0.1
  }

  # AAV emax per gene (shared between constructs)
  aav_emax <- rnorm(N_GENES, 0, AAV_EMAX_SD)

  # Generate counts for both constructs
  counts_act <- matrix(0L, nrow = N_GENES, ncol = n_samples)  # PRNP173-like
  counts_ref <- matrix(0L, nrow = N_GENES, ncol = n_samples)  # PRNP183-like

  for (j in 1:N_GENES) {
    for (i in 1:n_samples) {
      base_mu <- max(basemeans[j] * sf[i], 0.01)

      # AAV effect (shared)
      aav_frac <- 1 / (1 + exp(-AAV_HILL * (ld_rep[i] - AAV_LOGEC50)))
      mu_aav <- base_mu * exp(aav_emax[j] * aav_frac)

      # Reference: AAV only
      phi_ref <- 1 / dispersions[j]
      counts_ref[j, i] <- as.integer(rnegbin(1, mu = max(mu_aav, 0.01), theta = phi_ref))

      # Active: AAV + CHARM (for off-targets)
      mu_act <- mu_aav
      if (labels[j]) {
        charm_frac <- 1 / (1 + exp(-ot_hill[j] * (ld_rep[i] - ot_logec50[j])))
        mu_act <- mu_act * exp(log_emax * charm_frac)
      }
      phi_act <- 1 / dispersions[j]
      counts_act[j, i] <- as.integer(rnegbin(1, mu = max(mu_act, 0.01), theta = phi_act))
    }
  }

  list(
    counts_act = counts_act,
    counts_ref = counts_ref,
    ld_rep     = ld_rep,
    doses_rep  = rep(DOSES_MOI[dose_idx], each = N_REPS),
    sf         = sf,
    labels     = labels,
    n_samples  = n_samples
  )
}

# ══════════════════════════════════════════════════════════════════════════════
# DESeq2 Wald test (2 or 3 doses, active construct only)
# ══════════════════════════════════════════════════════════════════════════════

run_wald <- function(sim) {
  n_s <- sim$n_samples
  dose_factor <- factor(sim$doses_rep)

  col_data <- data.frame(
    condition = dose_factor,
    row.names = paste0("S", 1:n_s)
  )

  # Use active construct counts
  count_mat <- sim$counts_act
  colnames(count_mat) <- paste0("S", 1:n_s)
  rownames(count_mat) <- paste0("gene_", 1:nrow(count_mat))

  dds <- DESeqDataSetFromMatrix(
    countData = count_mat,
    colData = col_data,
    design = ~ condition
  )
  sizeFactors(dds) <- sim$sf

  dds <- tryCatch(
    DESeq(dds, quiet = TRUE),
    error = function(e) NULL
  )
  if (is.null(dds)) return(rep(1, N_GENES))

  # Wald test: max dose vs control
  levels_sorted <- sort(levels(dose_factor))
  contrast_name <- paste0("condition_", levels_sorted[length(levels_sorted)],
                          "_vs_", levels_sorted[1])

  res <- tryCatch(
    results(dds, name = contrast_name),
    error = function(e) NULL
  )
  if (is.null(res)) return(rep(1, N_GENES))

  pvals <- res$pvalue
  pvals[is.na(pvals)] <- 1
  return(pvals)
}

# ══════════════════════════════════════════════════════════════════════════════
# GAM condition test (both constructs)
# ══════════════════════════════════════════════════════════════════════════════

run_gam <- function(sim) {
  n_s <- sim$n_samples

  # Stack both constructs
  counts_stacked <- cbind(sim$counts_act, sim$counts_ref)
  construct <- factor(c(rep("active", n_s), rep("reference", n_s)),
                      levels = c("reference", "active"))
  logdose   <- c(sim$ld_rep, sim$ld_rep)
  logsf     <- log(c(sim$sf, sim$sf))  # same sf structure for both

  pvals <- numeric(N_GENES)

  for (j in 1:N_GENES) {
    d <- data.frame(
      count     = as.integer(counts_stacked[j, ]),
      construct = construct,
      logdose   = logdose,
      logsf     = logsf
    )

    if (max(d$count) < 3) {
      pvals[j] <- 1
      next
    }

    fit_full <- tryCatch(
      gam(count ~ construct + s(logdose, by = construct, k = 5, bs = "cr") +
            offset(logsf),
          family = nb(), data = d, method = "REML"),
      error = function(e) NULL
    )
    fit_null <- tryCatch(
      gam(count ~ s(logdose, k = 5, bs = "cr") + offset(logsf),
          family = nb(), data = d, method = "REML"),
      error = function(e) NULL
    )

    if (is.null(fit_full) || is.null(fit_null)) {
      pvals[j] <- 1
      next
    }

    ll_full <- logLik(fit_full)
    ll_null <- logLik(fit_null)
    dev_diff <- 2 * (as.numeric(ll_full) - as.numeric(ll_null))
    df_diff <- max(attr(ll_full, "df") - attr(ll_null, "df"), 1)
    pvals[j] <- pchisq(max(dev_diff, 0), df = df_diff, lower.tail = FALSE)
  }

  return(pvals)
}

# ══════════════════════════════════════════════════════════════════════════════
# Metrics: sensitivity @ FPR < 0.1%
# ══════════════════════════════════════════════════════════════════════════════

compute_sensitivity <- function(pvals_list, labels_list) {
  # Pool across simulations
  all_pvals  <- unlist(pvals_list)
  all_labels <- unlist(labels_list)

  n_pos <- sum(all_labels)
  n_neg <- sum(!all_labels)

  # Convert p-values to scores (1 - p)
  scores <- 1 - all_pvals

  thresholds <- sort(unique(scores), decreasing = TRUE)
  if (length(thresholds) > 500) {
    idx <- round(seq(1, length(thresholds), length.out = 500))
    thresholds <- thresholds[idx]
  }

  best_sens <- 0
  for (t in thresholds) {
    tp <- sum(scores >= t & all_labels)
    fp <- sum(scores >= t & !all_labels)
    fpr <- fp / max(n_neg, 1)
    if (fpr < 0.001) {
      sens <- tp / max(n_pos, 1)
      best_sens <- max(best_sens, sens)
    }
  }

  return(best_sens)
}

# ══════════════════════════════════════════════════════════════════════════════
# Main sweep
# ══════════════════════════════════════════════════════════════════════════════

cat("Simulation power sweep: GAM vs DESeq2 Wald\n")
cat(sprintf("Grid: %d emax × %d basemean × %d configs × %d sims\n",
            length(EMAX_GRID), length(BASEMEAN_GRID), length(DOSE_CONFIGS), N_SIMS))
cat(sprintf("Genes per sim: %d OT + %d BG = %d\n", N_OT, N_BG, N_GENES))

n_emax <- length(EMAX_GRID)
n_base <- length(BASEMEAN_GRID)

# Results matrices
results <- list()
for (cfg in DOSE_CONFIGS) {
  results[[cfg$name]] <- matrix(0, nrow = n_emax, ncol = n_base)
}

t0 <- proc.time()["elapsed"]
total_cells <- n_emax * n_base * length(DOSE_CONFIGS)
cell_count <- 0

for (ci in seq_along(DOSE_CONFIGS)) {
  cfg <- DOSE_CONFIGS[[ci]]
  cat(sprintf("\n── %s (doses: %s) ──\n", cfg$name,
              paste(DOSES_MOI[cfg$idx], collapse = ", ")))

  for (ei in 1:n_emax) {
    for (bi in 1:n_base) {
      emax <- EMAX_GRID[ei]
      bm   <- BASEMEAN_GRID[bi]

      all_pvals  <- list()
      all_labels <- list()

      for (sim_i in 1:N_SIMS) {
        set.seed(ci * 100000 + ei * 1000 + bi * 10 + sim_i)

        sim <- simulate_data(cfg$idx, emax, bm)

        if (grepl("Wald", cfg$name)) {
          pvals <- run_wald(sim)
        } else {
          pvals <- run_gam(sim)
        }

        all_pvals[[sim_i]]  <- pvals
        all_labels[[sim_i]] <- sim$labels
      }

      sens <- compute_sensitivity(all_pvals, all_labels)
      results[[cfg$name]][ei, bi] <- sens

      cell_count <- cell_count + 1
      elapsed <- as.numeric(proc.time()["elapsed"] - t0)
      cat(sprintf("  [%d/%d] emax=%.0f%% base=%4.0f → sens=%.3f  (%.0fs)\n",
                  cell_count, total_cells, emax * 100, bm, sens, elapsed))
    }
  }
}

# ══════════════════════════════════════════════════════════════════════════════
# Print results
# ══════════════════════════════════════════════════════════════════════════════

cat("\n")
cat(strrep("=", 80), "\n")
cat("SENSITIVITY @ FPR < 0.1%\n")
cat(strrep("=", 80), "\n")

for (cfg in DOSE_CONFIGS) {
  cat(sprintf("\n── %s ──\n", cfg$name))
  cat(sprintf("%-12s", "emax\\base"))
  for (bm in BASEMEAN_GRID) cat(sprintf("%8.0f", bm))
  cat("\n")
  cat(strrep("-", 12 + 8 * n_base), "\n")

  for (ei in 1:n_emax) {
    cat(sprintf("%-12s", sprintf("%.0f%%", EMAX_GRID[ei] * 100)))
    for (bi in 1:n_base) {
      cat(sprintf("%8.3f", results[[cfg$name]][ei, bi]))
    }
    cat("\n")
  }
}

# Summary
cat("\n")
cat(strrep("=", 60), "\n")
cat("SUMMARY (mean sensitivity across grid)\n")
cat(strrep("-", 60), "\n")
for (cfg in DOSE_CONFIGS) {
  m <- mean(results[[cfg$name]])
  f90 <- mean(results[[cfg$name]] >= 0.9)
  cat(sprintf("  %-15s  mean=%.3f  frac≥90%%=%.3f\n", cfg$name, m, f90))
}

elapsed <- as.numeric(proc.time()["elapsed"] - t0)
cat(sprintf("\nTotal time: %.0fs\n", elapsed))
