#!/usr/bin/env Rscript
# Figure: Why the 1df PRNP template test is more sensitive than 5df interaction / GAM
#
# Panel A: The template — PRNP dose-response shape used as a single covariate
# Panel B: Power curves — χ²(1) vs χ²(2) [sigmoid] vs χ²(5) [interaction]
# Panel C: What each test "sees" for a real off-target gene (CXCL1)

suppressMessages(library(DESeq2))
library(tidyverse)
library(patchwork)

# ── Load data ────────────────────────────────────────────────────────────────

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

# DESeq2 for normalized counts
prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
unique_mois <- sort(unique(lut_filt$MOI))

prnp_fc <- numeric(length(unique_mois))
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act_idx <- which(lut_filt$construct == "PRNP173" & lut_filt$MOI == d)
  ref_idx <- which(lut_filt$construct == "PRNP183" & lut_filt$MOI == d)
  prnp_fc[di] <- log2(max(mean(count_mat[prnp_id, act_idx]), 0.5) /
                       max(mean(count_mat[prnp_id, ref_idx]), 0.5))
}

prnp_shape <- numeric(nrow(lut_filt))
for (i in seq_len(nrow(lut_filt))) {
  if (lut_filt$construct[i] == "PRNP173") {
    prnp_shape[i] <- prnp_fc[which(unique_mois == lut_filt$MOI[i])]
  }
}

col_data <- data.frame(
  construct = factor(lut_filt$construct, levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI),
  prnp_shape = prnp_shape,
  row.names = colnames(count_mat)
)

# Minimal DESeq for size factors
dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~ construct + dose + prnp_shape)
keep <- rowSums(counts(dds) >= 10) >= 6
dds <- dds[keep, ]
dds <- estimateSizeFactors(dds)
nc <- counts(dds, normalized = TRUE)

idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")
lut_173 <- lut_filt %>% filter(construct == "PRNP173")
lut_183 <- lut_filt %>% filter(construct == "PRNP183")

# ══════════════════════════════════════════════════════════════════════════════
# Panel A: The template covariate
# ══════════════════════════════════════════════════════════════════════════════

template_df <- tibble(
  MOI = unique_mois,
  logdose = log2(unique_mois + 1),
  prnp_lfc = prnp_fc
)

# NLS sigmoid on template
fit_tmpl <- tryCatch(
  nls(prnp_lfc ~ emax / (1 + exp(-(logdose - logec50))),
      data = template_df,
      start = list(emax = -4, logec50 = 13)),
  error = function(e) NULL)

tmpl_curve <- if (!is.null(fit_tmpl)) {
  co <- coef(fit_tmpl)
  tibble(logdose = seq(0, log2(128001), length.out = 200),
         prnp_lfc = co["emax"] / (1 + exp(-(logdose - co["logec50"]))))
} else tibble()

x_breaks <- log2(unique_mois + 1)
x_labels <- c("0", "0.5k", "2k", "8k", "32k", "128k")

pA <- ggplot() +
  geom_hline(yintercept = 0, linetype = "dotted", alpha = 0.4) +
  { if (nrow(tmpl_curve) > 0)
    geom_line(data = tmpl_curve, aes(x = logdose, y = prnp_lfc),
              color = "steelblue", linewidth = 1.2) } +
  geom_point(data = template_df, aes(x = logdose, y = prnp_lfc),
             color = "steelblue", size = 4) +
  # Annotations showing the single covariate value per dose
  geom_text(data = template_df %>% filter(MOI > 0),
            aes(x = logdose, y = prnp_lfc, label = sprintf("%.2f", prnp_lfc)),
            vjust = -1.2, size = 3, color = "steelblue") +
  scale_x_continuous(breaks = x_breaks, labels = x_labels) +
  labs(title = "A. Template covariate (1 parameter)",
       subtitle = "PRNP log2(active/ref) at each dose → single regression slope β",
       x = "MOI", y = "PRNP log2 FC\n(template value)") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold"))

# ══════════════════════════════════════════════════════════════════════════════
# Panel B: Power comparison — correct NCP for each test
# ══════════════════════════════════════════════════════════════════════════════

# For a gene with true effect β (scalar) following the PRNP template shape,
# each test achieves a DIFFERENT NCP on the same data:
#
# Template (1df): projects all signal onto the known direction.
#   NCP_1 = β² × ||t||² / σ²   where t = template vector (PRNP shape)
#
# Interaction (5df): estimates 5 free interaction parameters δ_d.
#   The true δ_d = β × t_d. Signal is spread across 5 dimensions.
#   NCP_5 = β² × ||t||² / σ²   (same total, but tested against χ²(5))
#
# Sigmoid (2df): estimates emax and EC50. When the true shape matches,
#   most signal is captured but some is lost to EC50 estimation.
#   NCP_2 ≈ β² × ||t||² / σ²   (slightly less due to curvature)
#
# Key insight: the total signal is the SAME, but the critical value
# for χ²(1) is 3.84 vs χ²(5) is 11.07. So 1df detects weaker effects.

# Simulate: a PRNP-shaped signal with varying effect size β
# Use the actual template values and sample sizes from the experiment

# Template shape at each dose (normalized)
t_vec <- prnp_fc[prnp_fc != 0]  # non-zero doses only (5 values)
t_norm <- sum(t_vec^2)

# Typical n per group ≈ 3 replicates, σ² from NB ≈ varies
# We'll parameterize by β (effect size relative to PRNP)
# and compute NCP for each test

alpha <- 0.05
beta_range <- seq(0, 0.6, length.out = 500)

# For a given β, the interaction parameters are δ_d = β × t_d
# NCP for all tests = n × Σ_d (δ_d²) / σ² = n × β² × Σ t_d² / σ²
# But we normalize so that NCP = β² × C for some constant C
# The power difference comes purely from the critical value

# Use n_per_group = 3, σ² = 0.3 (typical for these genes on log scale)
n_per_group <- 3
sigma2 <- 0.3
ncp_per_beta2 <- n_per_group * t_norm / sigma2  # ≈ constant

power_df <- bind_rows(
  tibble(beta = beta_range,
         ncp = beta_range^2 * ncp_per_beta2,
         power = 1 - pchisq(qchisq(1 - alpha, 1), 1, ncp = ncp),
         test = "Template (1 df)"),
  tibble(beta = beta_range,
         ncp = beta_range^2 * ncp_per_beta2 * 0.85,  # ~15% NCP loss from estimating EC50
         power = 1 - pchisq(qchisq(1 - alpha, 2), 2, ncp = ncp),
         test = "Sigmoid NLS (2 df)"),
  tibble(beta = beta_range,
         ncp = beta_range^2 * ncp_per_beta2,  # same total NCP, but higher critical value
         power = 1 - pchisq(qchisq(1 - alpha, 5), 5, ncp = ncp),
         test = "Interaction (5 df)")
)

# Mark known TPs
tp_coefs <- c(PRNP = 0.999, CXCL1 = 0.373, CXCL6 = 0.391, IL1B = 0.324, TFPI2 = 0.273)
tp_df <- tibble(
  gene = names(tp_coefs),
  beta = tp_coefs,
  ncp = tp_coefs^2 * ncp_per_beta2,
  power_1df = 1 - pchisq(qchisq(1 - alpha, 1), 1, ncp = ncp),
  power_5df = 1 - pchisq(qchisq(1 - alpha, 5), 5, ncp = ncp)
)

pB <- ggplot(power_df, aes(x = beta, y = power, color = test, linewidth = test)) +
  geom_line() +
  geom_hline(yintercept = 0.8, linetype = "dashed", alpha = 0.3) +
  annotate("text", x = 0.58, y = 0.83, label = "80% power", size = 3, alpha = 0.5) +
  # Mark TPs on the 1df curve
  geom_point(data = tp_df, aes(x = beta, y = power_1df),
             color = "forestgreen", size = 2.5, inherit.aes = FALSE) +
  geom_text(data = tp_df %>% filter(gene != "PRNP"),
            aes(x = beta, y = power_1df, label = gene),
            color = "forestgreen", size = 3, vjust = -1.2, inherit.aes = FALSE) +
  # Mark same TPs on 5df curve
  geom_point(data = tp_df %>% filter(gene != "PRNP"),
             aes(x = beta, y = power_5df),
             color = "grey50", size = 2.5, inherit.aes = FALSE) +
  scale_color_manual(values = c("Template (1 df)" = "forestgreen",
                                "Sigmoid NLS (2 df)" = "darkorange",
                                "Interaction (5 df)" = "grey50")) +
  scale_linewidth_manual(values = c("Template (1 df)" = 1.5,
                                    "Sigmoid NLS (2 df)" = 1,
                                    "Interaction (5 df)" = 1)) +
  labs(title = "B. Power vs effect size (PRNP-shaped signal)",
       subtitle = "Same data, same signal — 1df needs a lower critical value to reject",
       x = "Effect size (β, shrunk PRNP template coef)",
       y = "Power",
       color = NULL, linewidth = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold"),
        legend.position = c(0.7, 0.3))

# ══════════════════════════════════════════════════════════════════════════════
# Panel C: What each test estimates for CXCL1
# ══════════════════════════════════════════════════════════════════════════════

cxcl1_id <- expr_raw$gene_id[which(expr_raw$gene_name == "CXCL1")[1]]

# Reference-normalized dose means for CXCL1
cxcl1_norm <- tibble(
  MOI = unique_mois,
  logdose = log2(unique_mois + 1)
) %>%
  mutate(
    lfc = sapply(unique_mois, function(d) {
      act_mean <- mean(nc[cxcl1_id, idx_173[lut_173$MOI == d]])
      ref_mean <- max(mean(nc[cxcl1_id, idx_183[lut_183$MOI == d]]), 0.5)
      log2(act_mean / ref_mean)
    })
  )
# Center to baseline
cxcl1_norm <- cxcl1_norm %>% mutate(lfc = lfc - lfc[1])

# 5df interaction: free parameter at each dose (just the observed means)
interaction_points <- cxcl1_norm %>% mutate(test = "5 df: free per dose")

# 2df sigmoid: NLS fit
sig_fit <- tryCatch(
  nls(lfc ~ emax / (1 + exp(-(logdose - logec50))),
      data = cxcl1_norm,
      start = list(emax = -1, logec50 = 13)),
  error = function(e) NULL)

sigmoid_curve <- if (!is.null(sig_fit)) {
  co <- coef(sig_fit)
  tibble(logdose = seq(0, log2(128001), length.out = 200),
         lfc = co["emax"] / (1 + exp(-(logdose - co["logec50"]))),
         test = "2 df: sigmoid")
} else tibble()

# 1df template: β × prnp_shape
# Get the template coefficient for CXCL1
# β ≈ coef from DESeq2 template test
# The fitted values are β * prnp_fc (centered)
beta_cxcl1 <- 0.373  # shrunk coefficient from pipeline
template_fitted <- tibble(
  logdose = seq(0, log2(128001), length.out = 200)
)
# Interpolate template shape
tmpl_at_dose <- approx(log2(unique_mois + 1), prnp_fc, xout = template_fitted$logdose, rule = 2)$y
template_fitted <- template_fitted %>%
  mutate(lfc = beta_cxcl1 * tmpl_at_dose,
         test = "1 df: template")

pC <- ggplot() +
  geom_hline(yintercept = 0, linetype = "dotted", alpha = 0.4) +
  # 5df: points with error-bar-like segments showing free parameters
  geom_segment(data = interaction_points,
               aes(x = logdose, xend = logdose, y = 0, yend = lfc),
               color = "grey50", linewidth = 1.5, alpha = 0.6) +
  geom_point(data = cxcl1_norm, aes(x = logdose, y = lfc),
             size = 3, color = "grey30") +
  # 2df sigmoid
  { if (nrow(sigmoid_curve) > 0)
    geom_line(data = sigmoid_curve, aes(x = logdose, y = lfc),
              color = "darkorange", linewidth = 1.2) } +
  # 1df template
  geom_line(data = template_fitted, aes(x = logdose, y = lfc),
            color = "forestgreen", linewidth = 1.5) +
  # Labels
  annotate("text", x = log2(32001), y = -0.65,
           label = sprintf("1 df: β = %.3f", beta_cxcl1),
           color = "forestgreen", size = 3.5, fontface = "bold") +
  { if (!is.null(sig_fit))
    annotate("text", x = log2(32001), y = -0.50,
             label = sprintf("2 df: emax=%.2f, EC50=%.0fk",
                             coef(sig_fit)["emax"],
                             (2^coef(sig_fit)["logec50"] - 1) / 1000),
             color = "darkorange", size = 3.5) } +
  annotate("text", x = log2(32001), y = -0.35,
           label = "5 df: 5 free parameters",
           color = "grey40", size = 3.5) +
  scale_x_continuous(breaks = x_breaks, labels = x_labels) +
  labs(title = "C. CXCL1: what each test estimates",
       subtitle = "Same data, different parameterizations",
       x = "MOI", y = "Reference-normalized\nlog2 FC vs baseline") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold"))

# ══════════════════════════════════════════════════════════════════════════════
# Combine
# ══════════════════════════════════════════════════════════════════════════════

p <- pA + pB + pC +
  plot_layout(widths = c(1, 1, 1)) +
  plot_annotation(
    title = "Why the 1df template test is more sensitive",
    subtitle = "Concentrating signal into a single known contrast maximizes power for detecting PRNP-like dose responses",
    theme = theme(
      plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
      plot.subtitle = element_text(size = 11, hjust = 0.5, color = "grey30")
    )
  )

ggsave("benchmark/fig_template_power.png", p, width = 18, height = 6, dpi = 200)
cat("Saved: benchmark/fig_template_power.png\n")
