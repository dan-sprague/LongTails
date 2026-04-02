#!/usr/bin/env Rscript
# Hierarchical 4PL on GAM-significant CHARM hits using brms.
#
# Takes genes with divergent dose-response between PRNP173 and PRNP183
# (from gam_charm.R), fits a hierarchical Bayesian 4PL:
#
#   count ~ NB(mu, phi)
#   log(mu) = log(ref_mean * sf) + offset + emax * inv_logit(hill * (logdose - logecfifty))
#
#   offset     ~ N(mu_offset, sigma_offset)     per gene (group-level)
#   emax       ~ N(mu_emax, sigma_emax)         per gene (group-level)
#   logecfifty ~ N(mu_ec50, sigma_ec50)         per gene (group-level)  ← hierarchy
#   hill       ~ N(mu_hill, sigma_hill)         per gene (group-level)  ← hierarchy
#
# Reference-normalized: PRNP173 counts with PRNP183 dose-matched means as offset.

library(brms)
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
    ),
    log_dose = log2(MOI + 1)
  )

expr_raw <- read_tsv(file.path(data_dir, "PMJTDJ_results",
                               "PMJTDJ-expression-matrix.tsv"),
                     show_col_types = FALSE)

count_cols <- grep("_count$", names(expr_raw), value = TRUE)
sample_nums <- as.integer(gsub("PMJTDJ_(\\d+)_count", "\\1", count_cols))
col_map <- setNames(count_cols, as.character(sample_nums))

# Split by construct
lut_173 <- lut %>% filter(construct == "PRNP173") %>% arrange(num)
lut_183 <- lut %>% filter(construct == "PRNP183") %>% arrange(num)

count_mat_173 <- as.matrix(expr_raw[, col_map[as.character(lut_173$num)]])
count_mat_183 <- as.matrix(expr_raw[, col_map[as.character(lut_183$num)]])
rownames(count_mat_173) <- expr_raw$gene_name
rownames(count_mat_183) <- expr_raw$gene_name

# Size factors for PRNP173
geo_means <- exp(rowMeans(log(count_mat_173 + 1)))
ratios <- sweep(count_mat_173 + 1, 1, geo_means, "/")
sf_173 <- apply(ratios, 2, median)
sf_173 <- sf_173 / exp(mean(log(sf_173)))

# Size factors for PRNP183
geo_means_183 <- exp(rowMeans(log(count_mat_183 + 1)))
ratios_183 <- sweep(count_mat_183 + 1, 1, geo_means_183, "/")
sf_183 <- apply(ratios_183, 2, median)
sf_183 <- sf_183 / exp(mean(log(sf_183)))

# Dose-matched reference means (PRNP183) per gene
unique_doses <- sort(unique(lut_183$MOI))

ref_mean_matrix <- matrix(NA, nrow = nrow(expr_raw), ncol = nrow(lut_173))
for (d in unique_doses) {
  ref_idx <- which(lut_183$MOI == d)
  act_idx <- which(lut_173$MOI == d)
  for (j in 1:nrow(expr_raw)) {
    ref_mean <- max(mean(count_mat_183[j, ref_idx] / sf_183[ref_idx]), 0.1)
    ref_mean_matrix[j, act_idx] <- ref_mean
  }
}

# ── Select significant CHARM hits ────────────────────────────────────────────

# Top CHARM-like genes from GAM analysis (hardcoded from results)
# Taking genes with p < 0.01 from the GAM condition test, CHARM direction
charm_genes <- c("PRNP", "CXCL1", "CXCL6", "IL1A", "MIR147B", "ZNF726",
                 "IL1B", "CXCL5", "STRA6", "MMP1", "C3", "C15orf48",
                 "TNFAIP6", "KIAA1755", "GJD3", "TFPI2", "CXCL2",
                 "C1QTNF1", "CMKLR1", "CXCL3")

cat(sprintf("Fitting hierarchical 4PL on %d CHARM-candidate genes\n", length(charm_genes)))

# ── Build long-format data ────────────────────────────────────────────────────

data_long <- tibble()

for (gene in charm_genes) {
  j <- which(expr_raw$gene_name == gene)
  if (length(j) == 0) next
  j <- j[1]

  for (i in seq_len(nrow(lut_173))) {
    data_long <- bind_rows(data_long, tibble(
      gene = gene,
      count = as.integer(round(count_mat_173[j, i])),
      logdose = lut_173$log_dose[i],
      logsf = log(sf_173[i]),
      logrefmean = log(ref_mean_matrix[j, i])
    ))
  }
}

# Combined offset
data_long <- data_long %>%
  mutate(
    logoffset = logrefmean + logsf,
    gene = factor(gene)
  )

cat(sprintf("Data: %d observations, %d genes, %d samples per gene\n",
            nrow(data_long), length(unique(data_long$gene)),
            nrow(data_long) / length(unique(data_long$gene))))

# ── brms hierarchical 4PL ────────────────────────────────────────────────────

# Nonlinear formula with log link:
# log(mu) = logoffset + offset + emax * inv_logit(hill * (logdose - logecfifty))
#
# All 4 params get population-level intercept + gene-level random effect

formula_4pl <- bf(
  count ~ logoffset + offset + emax * inv_logit(hill * (logdose - logecfifty)),
  offset     ~ 1 + (1 | gene),
  emax       ~ 1 + (1 | gene),
  logecfifty ~ 1 + (1 | gene),
  hill       ~ 1 + (1 | gene),
  nl = TRUE
)

# Weakly informative priors
priors <- c(
  # Population-level (fixed effects)
  prior(normal(0, 1), nlpar = "offset"),
  prior(normal(-1.5, 1.5), nlpar = "emax"),       # knockdown expected
  prior(normal(13, 3), nlpar = "logecfifty"),      # ~ PRNP's EC50 region
  prior(normal(1, 1), nlpar = "hill"),             # hill ~ 1
  # Group-level SDs
  prior(exponential(2), class = "sd", nlpar = "offset"),
  prior(exponential(1), class = "sd", nlpar = "emax"),
  prior(exponential(1), class = "sd", nlpar = "logecfifty"),
  prior(exponential(1), class = "sd", nlpar = "hill")
)

cat("\nFitting brms model (this may take a few minutes)...\n")

fit <- brm(
  formula_4pl,
  data = data_long,
  family = negbinomial(link = "log"),
  prior = priors,
  chains = 4,
  cores = 4,
  iter = 4000,
  warmup = 1500,
  seed = 42,
  control = list(adapt_delta = 0.95, max_treedepth = 12),
  silent = 2,
  refresh = 500
)

cat("\n══════════════════════════════════════════════════════════\n")
cat("MODEL SUMMARY\n")
cat("══════════════════════════════════════════════════════════\n\n")
print(summary(fit))

# ── Extract hierarchical estimates ────────────────────────────────────────────

cat("\n══════════════════════════════════════════════════════════\n")
cat("POPULATION-LEVEL (shared CHARM parameters)\n")
cat("══════════════════════════════════════════════════════════\n\n")

fixef_df <- fixef(fit)
print(fixef_df)

pop_ec50 <- fixef_df["logecfifty_Intercept", "Estimate"]
pop_hill <- fixef_df["hill_Intercept", "Estimate"]
pop_emax <- fixef_df["emax_Intercept", "Estimate"]

cat(sprintf("\nPopulation EC50: 2^%.2f - 1 = %.0f MOI\n", pop_ec50, 2^pop_ec50 - 1))
cat(sprintf("Population Hill: %.2f\n", pop_hill))
cat(sprintf("Population Emax: %.3f (%.1f%% knockdown)\n",
            pop_emax, (1 - exp(pop_emax)) * 100))

# ── Per-gene random effects ──────────────────────────────────────────────────

cat("\n══════════════════════════════════════════════════════════\n")
cat("PER-GENE ESTIMATES (population + random effect)\n")
cat("══════════════════════════════════════════════════════════\n\n")

ranef_df <- ranef(fit)

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")

gene_estimates <- tibble(
  gene = levels(data_long$gene)
) %>%
  mutate(
    emax = fixef_df["emax_Intercept", "Estimate"] +
           ranef_df$gene[gene, "Estimate", "emax_Intercept"],
    logec50 = fixef_df["logecfifty_Intercept", "Estimate"] +
              ranef_df$gene[gene, "Estimate", "logecfifty_Intercept"],
    hill = fixef_df["hill_Intercept", "Estimate"] +
           ranef_df$gene[gene, "Estimate", "hill_Intercept"],
    ec50_moi = 2^logec50 - 1,
    pct_kd = (1 - exp(emax)) * 100,
    is_tp = gene %in% TPS
  ) %>%
  arrange(emax)

cat(sprintf("%-15s %8s %8s %10s %8s %6s %4s\n",
            "Gene", "emax", "logEC50", "EC50(MOI)", "hill", "pct_kd", "TP"))
cat(strrep("-", 70), "\n")

for (i in 1:nrow(gene_estimates)) {
  r <- gene_estimates[i, ]
  tp <- ifelse(r$is_tp, "***", "")
  cat(sprintf("%-15s %8.3f %8.2f %10.0f %8.2f %5.1f%% %4s\n",
              r$gene, r$emax, r$logec50, r$ec50_moi, r$hill, r$pct_kd, tp))
}

# ── Group-level SDs (how much genes vary) ─────────────────────────────────────

cat("\n══════════════════════════════════════════════════════════\n")
cat("HIERARCHICAL SDs (between-gene variation)\n")
cat("══════════════════════════════════════════════════════════\n\n")

varcor <- VarCorr(fit)
print(varcor)

cat("\nDone!\n")
