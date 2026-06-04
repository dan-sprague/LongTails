#!/usr/bin/env Rscript
# Fit sigmoid dose-response curves to PRNP expression data
# using NLS and brms (no special priors) to diagnose fitting issues.

library(tidyverse)
library(brms)

# ── 1. Load data ──────────────────────────────────────────────────────────────

data_dir <- file.path(dirname(getwd()), "u19_rnaseq", "data")

# LUT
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
    ),
    log_dose = log2(MOI + 1)
  )

# Expression matrix (genes x samples, with cpm and count columns)
expr_raw <- read_tsv(file.path(data_dir, "PMJTDJ_results",
                               "PMJTDJ-expression-matrix.tsv"),
                     show_col_types = FALSE)

# Extract PRNP row
prnp_row <- expr_raw %>% filter(gene_name == "PRNP")
stopifnot(nrow(prnp_row) == 1)

# Get count columns and map to sample numbers
count_cols <- grep("_count$", names(expr_raw), value = TRUE)
sample_nums <- as.integer(gsub("PMJTDJ_(\\d+)_count", "\\1", count_cols))

# Build tidy data frame: one row per sample
prnp_counts <- tibble(
  num   = sample_nums,
  count = as.numeric(prnp_row[1, count_cols])
) %>%
  inner_join(lut, by = "num")

# Also get CPM columns for reference
cpm_cols <- grep("_cpm$", names(expr_raw), value = TRUE)
cpm_nums <- as.integer(gsub("PMJTDJ_(\\d+)_cpm", "\\1", cpm_cols))
prnp_cpm <- tibble(
  num = cpm_nums,
  cpm = as.numeric(prnp_row[1, cpm_cols])
) %>%
  inner_join(lut, by = "num")

# Merge count and CPM
prnp_data <- prnp_counts %>%
  left_join(prnp_cpm %>% select(num, cpm), by = "num")

cat("\n══════════════════════════════════════════════════════════\n")
cat("PRNP data summary\n")
cat("══════════════════════════════════════════════════════════\n\n")

# Summary by construct and dose
summary_tbl <- prnp_data %>%
  group_by(construct, MOI) %>%
  summarise(
    n = n(),
    mean_count = mean(count),
    sd_count   = sd(count),
    mean_cpm   = mean(cpm),
    .groups = "drop"
  ) %>%
  arrange(construct, MOI)

print(summary_tbl, n = 50)

# Compute fold change relative to MOI=0 within each construct
baseline <- prnp_data %>%
  filter(MOI == 0) %>%
  group_by(construct) %>%
  summarise(baseline_mean = mean(count), .groups = "drop")

prnp_data <- prnp_data %>%
  left_join(baseline, by = "construct") %>%
  mutate(
    fold_change = count / baseline_mean,
    log2_fc     = log2(fold_change)
  )

cat("\n── Fold change at highest dose ──\n")
prnp_data %>%
  filter(MOI == max(MOI)) %>%
  group_by(construct) %>%
  summarise(
    mean_fc  = mean(fold_change),
    mean_pct_kd = (1 - mean(fold_change)) * 100,
    .groups = "drop"
  ) %>%
  print()

# ── 2. NLS Sigmoid Fit ───────────────────────────────────────────────────────

cat("\n══════════════════════════════════════════════════════════\n")
cat("NLS Sigmoid Fits (4-parameter log-logistic on counts)\n")
cat("══════════════════════════════════════════════════════════\n\n")

# Model: count = baseline * exp(emax * sigmoid(hill * (log_dose - logec50)))
# where sigmoid(x) = 1/(1+exp(-x))
#
# Equivalently on log scale:
#   log(count) = log(baseline) + emax / (1 + exp(-hill*(log_dose - logec50)))

fit_nls_sigmoid <- function(df, construct_name) {
  cat(sprintf("\n── Construct: %s ──\n", construct_name))

  d <- df %>% filter(construct == construct_name)

  # Starting values from data
  start_baseline <- mean(d$count[d$MOI == 0])
  start_emax_fc  <- mean(d$count[d$MOI == max(d$MOI)]) / start_baseline
  start_emax     <- log(start_emax_fc)
  start_logec50  <- median(d$log_dose[d$MOI > 0])
  start_hill     <- 1.0

  cat(sprintf("  Starting values: baseline=%.1f, emax=%.2f (fc=%.2f), logec50=%.2f, hill=%.2f\n",
              start_baseline, start_emax, start_emax_fc, start_logec50, start_hill))

  tryCatch({
    fit <- nls(
      count ~ baseline * exp(emax / (1 + exp(-hill * (log_dose - logec50)))),
      data = d,
      start = list(
        baseline = start_baseline,
        emax     = start_emax,
        logec50  = start_logec50,
        hill     = start_hill
      ),
      control = nls.control(maxiter = 200, tol = 1e-6, warnOnly = TRUE)
    )
    cat("  NLS converged!\n")
    print(summary(fit))

    # Extract parameters
    params <- coef(fit)
    cat(sprintf("\n  EC50 (MOI) = 2^%.2f - 1 = %.0f\n",
                params["logec50"], 2^params["logec50"] - 1))
    cat(sprintf("  Max knockdown = %.1f%%\n",
                (1 - exp(params["emax"])) * 100))
    cat(sprintf("  Hill = %.2f\n", params["hill"]))

    return(fit)
  }, error = function(e) {
    cat(sprintf("  NLS FAILED: %s\n", e$message))

    # Try with port algorithm and bounds
    cat("  Retrying with bounds (port algorithm)...\n")
    tryCatch({
      fit <- nls(
        count ~ baseline * exp(emax / (1 + exp(-hill * (log_dose - logec50)))),
        data = d,
        start = list(
          baseline = start_baseline,
          emax     = start_emax,
          logec50  = start_logec50,
          hill     = start_hill
        ),
        lower = c(baseline = 1, emax = -10, logec50 = 0, hill = 0.01),
        upper = c(baseline = start_baseline * 5, emax = 0, logec50 = 20, hill = 10),
        algorithm = "port",
        control = nls.control(maxiter = 500, warnOnly = TRUE)
      )
      cat("  Port algorithm converged!\n")
      print(summary(fit))

      params <- coef(fit)
      cat(sprintf("\n  EC50 (MOI) = 2^%.2f - 1 = %.0f\n",
                  params["logec50"], 2^params["logec50"] - 1))
      cat(sprintf("  Max knockdown = %.1f%%\n",
                  (1 - exp(params["emax"])) * 100))
      cat(sprintf("  Hill = %.2f\n", params["hill"]))
      return(fit)
    }, error = function(e2) {
      cat(sprintf("  Port also FAILED: %s\n", e2$message))
      return(NULL)
    })
  })
}

nls_fits <- list()
for (cstr in unique(prnp_data$construct)) {
  nls_fits[[cstr]] <- fit_nls_sigmoid(prnp_data, cstr)
}

# ── 3. brms Sigmoid Fit ──────────────────────────────────────────────────────

cat("\n══════════════════════════════════════════════════════════\n")
cat("brms Bayesian Sigmoid Fits (default priors)\n")
cat("══════════════════════════════════════════════════════════\n\n")

# Use a nonlinear brms formula for the sigmoid
# log(count) ~ log_baseline + emax * inv_logit(hill * (log_dose - logec50))
# brms parameterizes with inv_logit = 1/(1+exp(-x))

fit_brms_sigmoid <- function(df, construct_name) {
  cat(sprintf("\n── brms Construct: %s ──\n", construct_name))

  d <- df %>%
    filter(construct == construct_name) %>%
    mutate(logcount = log(count + 1),  # +1 to handle any zeros
           logdose = log_dose)

  # brms nonlinear model (no underscores in param names)
  bf_formula <- bf(
    logcount ~ logbaseline + emax * inv_logit(hill * (logdose - logecfifty)),
    logbaseline ~ 1,
    emax ~ 1,
    logecfifty ~ 1,
    hill ~ 1,
    nl = TRUE
  )

  # Use default (flat/weakly informative) priors - let brms pick them
  # Just check what brms would use:
  cat("  Default priors:\n")
  default_priors <- get_prior(bf_formula, data = d)
  print(default_priors %>% filter(prior != ""))

  fit <- brm(
    bf_formula,
    data = d,
    family = gaussian(),
    cores = 4,
    chains = 4,
    iter = 4000,
    warmup = 1000,
    seed = 42,
    silent = 2,
    refresh = 0
  )

  cat("\n  brms summary:\n")
  print(summary(fit))

  # Extract and interpret
  post <- as_draws_df(fit)
  cat(sprintf("\n  Posterior median EC50 (MOI) = 2^%.2f - 1 = %.0f\n",
              median(post$b_logecfifty_Intercept),
              2^median(post$b_logecfifty_Intercept) - 1))
  cat(sprintf("  Posterior median max knockdown = %.1f%%\n",
              (1 - exp(median(post$b_emax_Intercept))) * 100))
  cat(sprintf("  Posterior median Hill = %.2f\n",
              median(post$b_hill_Intercept)))

  return(fit)
}

brms_fits <- list()
for (cstr in unique(prnp_data$construct)) {
  brms_fits[[cstr]] <- fit_brms_sigmoid(prnp_data, cstr)
}

# ── 4. Diagnostic Plots ──────────────────────────────────────────────────────

cat("\n══════════════════════════════════════════════════════════\n")
cat("Generating diagnostic plots...\n")
cat("══════════════════════════════════════════════════════════\n")

# Prediction grid
dose_grid <- tibble(
  MOI = seq(0, 128000, length.out = 200),
  log_dose = log2(MOI + 1)
)

# Build prediction data frame
pred_df <- tibble()

for (cstr in names(nls_fits)) {
  fit <- nls_fits[[cstr]]
  if (!is.null(fit)) {
    params <- coef(fit)
    dose_grid_c <- dose_grid %>%
      mutate(
        construct = cstr,
        method = "NLS",
        pred_count = params["baseline"] *
          exp(params["emax"] / (1 + exp(-params["hill"] * (log_dose - params["logec50"]))))
      )
    pred_df <- bind_rows(pred_df, dose_grid_c)
  }
}

for (cstr in names(brms_fits)) {
  fit <- brms_fits[[cstr]]
  if (!is.null(fit)) {
    post <- as_draws_df(fit)
    lb <- median(post$b_logbaseline_Intercept)
    em <- median(post$b_emax_Intercept)
    lec <- median(post$b_logecfifty_Intercept)
    h <- median(post$b_hill_Intercept)

    dose_grid_c <- dose_grid %>%
      mutate(
        construct = cstr,
        method = "brms",
        pred_count = exp(lb + em / (1 + exp(-h * (log_dose - lec))))
      )
    pred_df <- bind_rows(pred_df, dose_grid_c)
  }
}

# Plot
p <- ggplot() +
  geom_point(data = prnp_data,
             aes(x = MOI, y = count, color = construct),
             alpha = 0.6, size = 2) +
  geom_line(data = pred_df,
            aes(x = MOI, y = pred_count, color = construct, linetype = method),
            linewidth = 1) +
  scale_x_log10(labels = scales::comma) +
  labs(
    title = "PRNP Sigmoid Dose-Response Fits",
    subtitle = "NLS (solid) vs brms default priors (dashed)",
    x = "MOI",
    y = "Count",
    color = "Construct",
    linetype = "Method"
  ) +
  theme_minimal(base_size = 14) +
  theme(legend.position = "bottom")

plot_path <- file.path(dirname(getwd()), "LongTails.jl", "benchmark", "prnp_sigmoid_fits.png")
ggsave(plot_path, p, width = 10, height = 6, dpi = 150)
cat(sprintf("\nPlot saved to: %s\n", plot_path))

# Also plot on log_dose scale
p2 <- ggplot() +
  geom_point(data = prnp_data,
             aes(x = log_dose, y = count, color = construct),
             alpha = 0.6, size = 2) +
  geom_line(data = pred_df,
            aes(x = log_dose, y = pred_count, color = construct, linetype = method),
            linewidth = 1) +
  labs(
    title = "PRNP Sigmoid Dose-Response Fits (log2 dose scale)",
    x = "log2(MOI + 1)",
    y = "Count",
    color = "Construct",
    linetype = "Method"
  ) +
  theme_minimal(base_size = 14) +
  theme(legend.position = "bottom")

plot_path2 <- file.path(dirname(getwd()), "LongTails.jl", "benchmark", "prnp_sigmoid_fits_logdose.png")
ggsave(plot_path2, p2, width = 10, height = 6, dpi = 150)
cat(sprintf("Plot saved to: %s\n", plot_path2))

cat("\nDone!\n")
