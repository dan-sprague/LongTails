#!/usr/bin/env Rscript
# Simulation: 1df template test vs 2-dose Wald test
#
# Compares sensitivity and specificity across biologically plausible scenarios:
#   - Null: no effect
#   - AAV artifact: shared dose effect in both constructs
#   - True CHARM: PRNP-shaped effect in active only
#   - AAV + CHARM: both effects present
#
# Parameters calibrated from PMJTDJ experiment.

suppressMessages(library(MASS))  # glm.nb
library(tidyverse)

set.seed(42)

# ══════════════════════════════════════════════════════════════════════════════
# Experimental design (matching PMJTDJ)
# ══════════════════════════════════════════════════════════════════════════════

doses <- c(0, 500, 2000, 8000, 32000, 128000)
logdoses <- log2(doses + 1)
n_doses <- length(doses)
n_reps <- 6  # replicates per construct × dose
constructs <- c("ref", "active")

# PRNP template (from real data)
prnp_template <- c(0.000, -0.099, -0.451, -1.477, -2.760, -4.311)

# Build sample table
samples <- expand.grid(
  construct = constructs,
  dose_idx = 1:n_doses,
  rep = 1:n_reps
) %>%
  mutate(
    dose = doses[dose_idx],
    logdose = logdoses[dose_idx],
    is_active = as.numeric(construct == "active"),
    prnp_shape = ifelse(is_active == 1, prnp_template[dose_idx], 0),
    dose_factor = factor(dose)
  )

n_samples <- nrow(samples)
cat(sprintf("Design: %d samples (%d per construct × dose)\n", n_samples, n_reps))

# Subset for single-dose test: only 32k MOI
high_dose_idx <- which(samples$dose == 32000)
n_2d <- length(high_dose_idx)

# ══════════════════════════════════════════════════════════════════════════════
# Simulation function
# ══════════════════════════════════════════════════════════════════════════════

simulate_gene <- function(base_mean, alpha, beta_charm, beta_aav, beta_construct, samples) {
  n <- nrow(samples)

  # Random per-gene construct baseline effect:
  # In reality, PRNP173 and PRNP183 differ for many genes due to
  # different viral constructs, integration sites, etc.
  # Draw a random construct shift for this gene ~ N(0, 0.15²)
  random_construct_shift <- rnorm(1, 0, 0.15)

  # Log mean: baseline + construct_noise + toxicity + AAV_dose + CHARM
  # construct_noise: random gene-level difference between constructs (dose-independent)
  # toxicity: active-construct only, EC50 ~ 64k MOI, Hill ~ 3
  #   Flat through 8k, barely starting at 32k, explodes at 128k
  # AAV_dose: dose-dependent effect in both constructs (log-linear)
  # CHARM: prnp_shape * beta_charm (active only, PRNP-shaped)
  tox_logec50 <- log2(64000 + 1)
  tox_hill <- 3.0
  tox_frac <- 1 / (1 + exp(-tox_hill * (samples$logdose - tox_logec50)))

  log_mu <- log(base_mean) +
    random_construct_shift * samples$is_active +          # random construct difference (every gene)
    beta_construct * samples$is_active * tox_frac +       # toxicity: active-only, late onset
    beta_aav * samples$logdose / max(samples$logdose) +   # AAV: scales with log-dose, both constructs
    beta_charm * samples$prnp_shape                       # CHARM: active only, PRNP shape

  mu <- exp(log_mu)
  theta <- 1 / alpha

  counts <- rnbinom(n, size = theta, mu = mu)
  return(counts)
}

# ══════════════════════════════════════════════════════════════════════════════
# Test functions
# ══════════════════════════════════════════════════════════════════════════════

run_template_test <- function(counts, samples, alpha) {
  # Full: ~ construct + dose_factor + prnp_shape
  # Null: ~ construct + dose_factor
  # LRT with 1 df, fixed theta = 1/alpha
  theta <- 1 / alpha
  df <- data.frame(
    y = counts,
    construct = samples$construct,
    dose_factor = samples$dose_factor,
    prnp_shape = samples$prnp_shape
  )

  fit_null <- tryCatch(
    glm(y ~ construct + dose_factor, data = df,
        family = negative.binomial(theta)),
    error = function(e) NULL)
  fit_full <- tryCatch(
    glm(y ~ construct + dose_factor + prnp_shape, data = df,
        family = negative.binomial(theta)),
    error = function(e) NULL)

  if (is.null(fit_null) || is.null(fit_full)) return(list(pval = 1, coef = 0))

  dev <- max(deviance(fit_null) - deviance(fit_full), 0)
  pval <- pchisq(dev, df = 1, lower.tail = FALSE)
  coef_val <- coef(fit_full)["prnp_shape"]

  list(pval = pval, coef = coef_val)
}

run_single_dose_wald <- function(counts, samples, high_idx, alpha) {
  # Single dose (32k): active vs reference fold change test
  # NB GLM: ~ construct (1 df)
  theta <- 1 / alpha
  df <- data.frame(
    y = counts[high_idx],
    construct = samples$construct[high_idx]
  )

  fit_null <- tryCatch(
    glm(y ~ 1, data = df, family = negative.binomial(theta)),
    error = function(e) NULL)
  fit_full <- tryCatch(
    glm(y ~ construct, data = df, family = negative.binomial(theta)),
    error = function(e) NULL)

  if (is.null(fit_null) || is.null(fit_full)) return(list(pval = 1, coef = 0))

  dev <- max(deviance(fit_null) - deviance(fit_full), 0)
  pval <- pchisq(dev, df = 1, lower.tail = FALSE)
  # Positive coef = active is LOWER than reference (knockdown direction)
  coef_val <- tryCatch({
    cc <- coef(fit_full)
    nm <- names(cc)
    if ("constructref" %in% nm) cc["constructref"]       # ref > active → positive = knockdown
    else if ("constructactive" %in% nm) -cc["constructactive"]  # flip: active < ref → positive
    else 0
  }, error = function(e) 0)

  list(pval = pval, coef = coef_val)
}

# ══════════════════════════════════════════════════════════════════════════════
# Sweep parameters
# ══════════════════════════════════════════════════════════════════════════════

# Biologically plausible ranges from PMJTDJ:
#   base_mean: ~500 (typical expressed gene)
#   alpha: 0.01-0.05 (DESeq2 dispersions for expressed genes)
#   beta_charm: 0-0.5 (shrunk coefficients range: TFPI2=0.27, CXCL1=0.37)
#   beta_aav: 0-0.3 (AAV dose effect magnitude)

base_mean <- 500
alpha_vals <- c(0.02, 0.05)
beta_charm_vals <- c(0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
beta_aav_vals <- c(0, 0.2)
beta_construct_vals <- c(-0.8, -0.5, -0.3, -0.2, 0, 0.2, 0.3, 0.5, 0.8)  # toxicity: negative = gene goes DOWN at high dose
n_sims <- 200

param_grid <- expand.grid(
  alpha = alpha_vals,
  beta_charm = beta_charm_vals,
  beta_aav = beta_aav_vals,
  beta_construct = beta_construct_vals
)

cat(sprintf("\nSimulation: %d parameter combos × %d sims = %d total fits\n",
            nrow(param_grid), n_sims, nrow(param_grid) * n_sims * 2))

# ══════════════════════════════════════════════════════════════════════════════
# Run simulation
# ══════════════════════════════════════════════════════════════════════════════

results <- list()
t0 <- proc.time()["elapsed"]

for (pi in 1:nrow(param_grid)) {
  alpha <- param_grid$alpha[pi]
  beta_charm <- param_grid$beta_charm[pi]
  beta_aav <- param_grid$beta_aav[pi]
  beta_construct <- param_grid$beta_construct[pi]

  if (pi %% 20 == 1) {
    cat(sprintf("  [%d/%d] α=%.2f, β_charm=%.2f, β_aav=%.2f, β_construct=%.2f...\n",
                pi, nrow(param_grid), alpha, beta_charm, beta_aav, beta_construct))
  }

  template_pvals <- numeric(n_sims)
  template_coefs <- numeric(n_sims)
  wald2d_pvals <- numeric(n_sims)
  wald2d_coefs <- numeric(n_sims)

  for (si in 1:n_sims) {
    counts <- simulate_gene(base_mean, alpha, beta_charm, beta_aav, beta_construct, samples)

    res_tmpl <- run_template_test(counts, samples, alpha)
    template_pvals[si] <- res_tmpl$pval
    template_coefs[si] <- res_tmpl$coef

    res_2d <- run_single_dose_wald(counts, samples, high_dose_idx, alpha)
    wald2d_pvals[si] <- res_2d$pval
    wald2d_coefs[si] <- res_2d$coef
  }

  results[[pi]] <- tibble(
    alpha = alpha,
    beta_charm = beta_charm,
    beta_aav = beta_aav,
    beta_construct = beta_construct,
    is_true_positive = beta_charm > 0,
    is_null = beta_charm == 0 & beta_aav == 0 & beta_construct == 0,
    is_construct_only = beta_charm == 0 & beta_construct != 0 & beta_aav == 0,
    # Primary off-target detection: p < 0.001 AND positive coefficient (knockdown direction)
    # Matches real pipeline: coef > 0 means gene tracks PRNP knockdown
    template_reject = mean(template_pvals < 0.001 & template_coefs > 0),
    wald2d_reject = mean(wald2d_pvals < 0.001 & wald2d_coefs > 0),
    template_coef_mean = mean(template_coefs, na.rm = TRUE)
  )
}

elapsed <- proc.time()["elapsed"] - t0
cat(sprintf("Done in %.0f seconds\n\n", elapsed))

res_df <- bind_rows(results)

# ══════════════════════════════════════════════════════════════════════════════
# Summary tables
# ══════════════════════════════════════════════════════════════════════════════

cat(strrep("=", 90), "\n")
cat("SPECIFICITY: CONSTRUCT BASELINE SHIFT (no CHARM, no AAV — just different expression)\n")
cat("The 2-dose test sees construct ≠ ref at high doses and calls it significant.\n")
cat("The template test sees no dose-dependent pattern and rejects.\n")
cat(strrep("-", 90), "\n")
construct_res <- res_df %>% filter(is_construct_only)
cat(sprintf("%-6s %-12s  %-20s  %-20s\n", "alpha", "β_construct", "Template (p<0.001)", "2-dose Wald (p<0.001)"))
for (i in 1:nrow(construct_res)) {
  r <- construct_res[i,]
  cat(sprintf("%-6.2f %-12.2f  %-20.3f  %-20.3f\n", r$alpha, r$beta_construct, r$template_reject, r$wald2d_reject))
}

cat("\n", strrep("=", 90), "\n")
cat("SENSITIVITY: TRUE CHARM (no AAV, no construct shift)\n")
cat(strrep("-", 90), "\n")
charm_res <- res_df %>% filter(beta_aav == 0, beta_charm > 0, beta_construct == 0)
cat(sprintf("%-6s %-10s  %-20s  %-20s\n", "alpha", "β_charm", "Template (p<0.001)", "2-dose Wald (p<0.001)"))
for (i in 1:nrow(charm_res)) {
  r <- charm_res[i,]
  cat(sprintf("%-6.2f %-10.2f  %-20.3f  %-20.3f\n", r$alpha, r$beta_charm, r$template_reject, r$wald2d_reject))
}

cat("\n", strrep("=", 90), "\n")
cat("SENSITIVITY WITH CONSTRUCT SHIFT (β_construct = 0.5, no AAV)\n")
cat("Gene has a big baseline construct difference PLUS a CHARM effect.\n")
cat(strrep("-", 90), "\n")
shift_res <- res_df %>% filter(beta_aav == 0, beta_construct == 0.5)
cat(sprintf("%-6s %-10s  %-20s  %-20s\n", "alpha", "β_charm", "Template (p<0.001)", "2-dose Wald (p<0.001)"))
for (i in 1:nrow(shift_res)) {
  r <- shift_res[i,]
  cat(sprintf("%-6.2f %-10.2f  %-20.3f  %-20.3f\n", r$alpha, r$beta_charm, r$template_reject, r$wald2d_reject))
}

# ══════════════════════════════════════════════════════════════════════════════
# Plot
# ══════════════════════════════════════════════════════════════════════════════

library(patchwork)

plot_data <- res_df %>%
  pivot_longer(cols = c(template_reject, wald2d_reject),
               names_to = "test", values_to = "detection_rate") %>%
  mutate(test = ifelse(test == "template_reject",
                       "PRNP template (all 6 doses, 1df LRT)",
                       "Fold change (PRNP173 vs 183 at 32k)"))

test_colors <- c("PRNP template (all 6 doses, 1df LRT)" = "steelblue",
                  "Fold change (PRNP173 vs 183 at 32k)" = "firebrick3")

# Panel 1: Sensitivity (no confounders)
p_sens <- plot_data %>%
  filter(beta_aav == 0, beta_charm > 0, beta_construct == 0) %>%
  ggplot(aes(x = beta_charm, y = detection_rate, color = test, linetype = factor(alpha))) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  scale_color_manual(values = test_colors) +
  scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
  labs(title = "A. True CHARM off-target",
       subtitle = "PRNP-shaped knockdown in PRNP173 only, no confounders",
       x = "CHARM effect size (log2 FC per unit PRNP template)",
       y = "Detection rate",
       color = NULL, linetype = "Dispersion (α)") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom", plot.title = element_text(face = "bold"),
        legend.box = "vertical", legend.margin = margin())

# Panel 2: Specificity — toxicity-associated genes (both directions)
p_spec <- plot_data %>%
  filter(beta_charm == 0, beta_aav == 0, beta_construct != 0) %>%
  ggplot(aes(x = beta_construct, y = detection_rate, color = test, linetype = factor(alpha))) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  geom_vline(xintercept = 0, linetype = "dotted", alpha = 0.3) +
  scale_color_manual(values = test_colors) +
  scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
  labs(title = "B. Toxicity Associated Genes",
       subtitle = "Gene changes at high dose in PRNP173 only (no CHARM). Negative = downregulated.",
       x = "Toxicity effect size (log2 FC at 128k MOI)",
       y = "False Positive Rate (1 - Specificity)",
       color = NULL, linetype = "Dispersion (α)") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom", plot.title = element_text(face = "bold"),
        legend.box = "vertical", legend.margin = margin())

# Panel 3: Sensitivity with toxicity confounding
p_confound <- plot_data %>%
  filter(beta_aav == 0, beta_construct == 0.5, beta_charm > 0) %>%
  ggplot(aes(x = beta_charm, y = detection_rate, color = test, linetype = factor(alpha))) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  scale_color_manual(values = test_colors) +
  scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
  labs(title = "C. CHARM + Toxicity Effects",
       subtitle = "CHARM recovery with toxicity",
       x = "CHARM effect size (log2 FC per unit PRNP template)",
       y = "Detection rate",
       color = NULL, linetype = "Dispersion (α)") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom", plot.title = element_text(face = "bold"),
        legend.box = "vertical", legend.margin = margin())

p_combined <- p_sens + p_spec + p_confound +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

p_combined <- p_combined +
  plot_annotation(
    title = "Sensitivity and Specificity Simulation Experiment",
    subtitle = sprintf("NB simulation: baseMean=%d, %d reps/cell, %d sims/condition, p < 0.001 threshold",
                       base_mean, n_reps, n_sims),
    theme = theme(
      plot.title = element_text(face = "bold", size = 15, hjust = 0.5),
      plot.subtitle = element_text(size = 10, hjust = 0.5, color = "grey40")
    )
  )

ggsave("benchmark/fig_simulation_template_vs_wald.png", p_combined,
       width = 18, height = 7, dpi = 200)
cat("\nSaved: benchmark/fig_simulation_template_vs_wald.png\n")

# ══════════════════════════════════════════════════════════════════════════════
# Standalone specificity figure
# ══════════════════════════════════════════════════════════════════════════════

spec_data <- plot_data %>%
  filter(beta_charm == 0, beta_aav == 0, beta_construct > 0)

p_specificity <- ggplot(spec_data,
       aes(x = beta_construct, y = 1 - detection_rate,
           color = test, linetype = factor(alpha))) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 3) +
  geom_hline(yintercept = 1, linetype = "dotted", alpha = 0.3) +
  scale_color_manual(values = test_colors) +
  scale_y_continuous(limits = c(0, 1.05), labels = scales::percent,
                     breaks = c(0, 0.25, 0.5, 0.75, 1.0)) +
  scale_x_continuous(breaks = sort(unique(spec_data$beta_construct))) +
  labs(title = "Specificity: genes that differ between constructs but are NOT off-targets",
       subtitle = "Gene has a fixed expression difference between PRNP173 and PRNP183 at all doses (no dose-dependent CHARM effect)",
       x = "Construct baseline difference (log2 fold change, PRNP173 vs PRNP183)",
       y = "Specificity (1 - false positive rate)",
       color = NULL, linetype = "NB dispersion (α)") +
  annotate("text", x = max(spec_data$beta_construct), y = 0.05,
           hjust = 1, size = 3.5, color = "grey40",
           label = sprintf("n = %d simulations per condition, p < 0.001 threshold", n_sims)) +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold", size = 14),
        plot.subtitle = element_text(size = 10, color = "grey30"),
        legend.position = "bottom",
        legend.box = "vertical",
        panel.grid.minor = element_blank())

ggsave("benchmark/fig_specificity.png", p_specificity,
       width = 10, height = 7, dpi = 200)
cat("Saved: benchmark/fig_specificity.png\n")
