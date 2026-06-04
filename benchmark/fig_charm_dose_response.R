#!/usr/bin/env Rscript
# CHARM dose-response figure: side-by-side panels with NLS sigmoids.
#
#   Left:  Raw PRNP173 fraction of baseline
#   Right: Reference-normalized (PRNP173 / PRNP183) fraction
#
# NLS 3PL (Hill=1) fit for PRNP and off-target weighted mean.
# Opacity scaled by shrunk coef relative to PRNP.

# ── Run the pipeline ──────────────────────────────────────────────────────────

source("benchmark/charm_pipeline.R")

library(patchwork)

cat("\n── Building figure ──\n")

norm_counts <- counts(dds, normalized = TRUE)
prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]

# ── Compute dose-level means per gene ────────────────────────────────────────

charm_ids <- res_all %>%
  filter(gene %in% charm_hits) %>%
  pull(gene_id)
charm_ids_in_nc <- intersect(charm_ids, rownames(norm_counts))

id_to_name <- setNames(
  ifelse(is.na(gene_display[charm_ids_in_nc]), charm_ids_in_nc, gene_display[charm_ids_in_nc]),
  charm_ids_in_nc
)

build_profiles <- function(gene_id) {
  gname <- id_to_name[gene_id]
  base_act <- idx_173[lut_173$MOI == 0]
  baseline_act <- max(mean(norm_counts[gene_id, base_act]), 1)
  base_ref <- idx_183[lut_183$MOI == 0]
  baseline_ref <- max(mean(norm_counts[gene_id, base_ref]), 1)

  tibble(
    MOI = unique_mois,
    logdose = log2(unique_mois + 1),
    gene_id = gene_id,
    gene = gname,
    frac_act = sapply(unique_mois, function(d) {
      mean(norm_counts[gene_id, idx_173[lut_173$MOI == d]]) / baseline_act
    }),
    frac_norm = sapply(unique_mois, function(d) {
      act_mean <- mean(norm_counts[gene_id, idx_173[lut_173$MOI == d]])
      ref_mean <- max(mean(norm_counts[gene_id, idx_183[lut_183$MOI == d]]), 0.5)
      (act_mean / ref_mean) / (baseline_act / baseline_ref)
    })
  )
}

all_profiles <- bind_rows(lapply(charm_ids_in_nc, build_profiles))

# Opacity scaled by shrunk coef relative to PRNP
prnp_coef <- res_all %>% filter(gene == "PRNP") %>% pull(coef) %>% `[`(1)
coef_map <- res_all %>%
  filter(gene_id %in% charm_ids_in_nc) %>%
  distinct(gene_id, .keep_all = TRUE) %>%
  mutate(alpha = pmin(coef / prnp_coef, 1),
         alpha = 0.05 + 0.90 * alpha) %>%
  select(gene_id, alpha)
alpha_map <- setNames(coef_map$alpha, coef_map$gene_id)
all_profiles <- all_profiles %>% mutate(alpha = alpha_map[gene_id])

# PRNP profiles
prnp_base_act <- idx_173[lut_173$MOI == 0]
prnp_baseline_act <- max(mean(norm_counts[prnp_id, prnp_base_act]), 1)
prnp_base_ref <- idx_183[lut_183$MOI == 0]
prnp_baseline_ref <- max(mean(norm_counts[prnp_id, prnp_base_ref]), 1)

prnp_profile <- tibble(
  MOI = unique_mois,
  logdose = log2(unique_mois + 1),
  frac_act = sapply(unique_mois, function(d) {
    mean(norm_counts[prnp_id, idx_173[lut_173$MOI == d]]) / prnp_baseline_act
  }),
  frac_norm = sapply(unique_mois, function(d) {
    act_mean <- mean(norm_counts[prnp_id, idx_173[lut_173$MOI == d]])
    ref_mean <- max(mean(norm_counts[prnp_id, idx_183[lut_183$MOI == d]]), 0.5)
    (act_mean / ref_mean) / (prnp_baseline_act / prnp_baseline_ref)
  })
)

# ── NLS 3PL sigmoid fits ─────────────────────────────────────────────────────

fit_sigmoid_nls <- function(data, y_col, start_emax = -0.5, start_logec50 = 13) {
  df <- data.frame(logdose = data$logdose, y = data[[y_col]])
  tryCatch({
    nls(y ~ 1 + emax / (1 + exp(-(logdose - logec50))),
        data = df,
        start = list(emax = start_emax, logec50 = start_logec50),
        control = nls.control(maxiter = 200, warnOnly = TRUE))
  }, error = function(e) NULL)
}

logdose_seq <- seq(0, log2(128001), length.out = 200)

# Weighted off-target means per dose
wt_map <- res_all %>%
  filter(gene_id %in% charm_ids_in_nc) %>%
  distinct(gene_id, .keep_all = TRUE) %>%
  select(gene_id, coef)
wt_vec <- setNames(wt_map$coef, wt_map$gene_id)

offtarget_means <- all_profiles %>%
  mutate(wt = wt_vec[gene_id]) %>%
  group_by(MOI, logdose) %>%
  summarise(
    frac_act = weighted.mean(frac_act, wt),
    frac_norm = weighted.mean(frac_norm, wt),
    .groups = "drop"
  )

cat("Fitting NLS sigmoids...\n")

prnp_nls_act <- fit_sigmoid_nls(prnp_profile, "frac_act", -0.9, 13)
prnp_nls_norm <- fit_sigmoid_nls(prnp_profile, "frac_norm", -0.9, 13)
ot_nls_act <- fit_sigmoid_nls(offtarget_means, "frac_act", -0.3, 14)
ot_nls_norm <- fit_sigmoid_nls(offtarget_means, "frac_norm", -0.5, 14)

make_curve <- function(fit) {
  if (is.null(fit)) return(tibble())
  co <- coef(fit)
  tibble(logdose = logdose_seq,
         frac = 1 + co["emax"] / (1 + exp(-(logdose_seq - co["logec50"]))))
}

prnp_curve_act <- make_curve(prnp_nls_act)
prnp_curve_norm <- make_curve(prnp_nls_norm)
ot_curve_act <- make_curve(ot_nls_act)
ot_curve_norm <- make_curve(ot_nls_norm)

for (nm in list(
  list("PRNP raw", prnp_nls_act), list("PRNP ref-norm", prnp_nls_norm),
  list("Off-target raw", ot_nls_act), list("Off-target ref-norm", ot_nls_norm))) {
  if (!is.null(nm[[2]])) {
    co <- coef(nm[[2]])
    cat(sprintf("  %s: emax=%.3f (%.1f%% KD), EC50=%.0f MOI\n",
                nm[[1]], co["emax"], -co["emax"] * 100, 2^co["logec50"] - 1))
  }
}

# ── Plot ─────────────────────────────────────────────────────────────────────

n_offtarget <- length(unique(all_profiles$gene))
x_breaks <- log2(unique_mois + 1)
x_labels <- c("0", "0.5k", "2k", "8k", "32k", "128k")

p1 <- ggplot() +
  geom_point(data = all_profiles,
             aes(x = logdose, y = frac_act, alpha = alpha),
             color = "firebrick3", size = 2) +
  geom_point(data = prnp_profile,
             aes(x = logdose, y = frac_act),
             color = "steelblue", size = 4) +
  geom_line(data = ot_curve_act, aes(x = logdose, y = frac),
            color = "red3", linewidth = 1.5) +
  geom_line(data = prnp_curve_act, aes(x = logdose, y = frac),
            color = "steelblue", linewidth = 1.5) +
  scale_alpha_identity() +
  geom_hline(yintercept = 1, linetype = "dotted", alpha = 0.5) +
  scale_x_continuous(breaks = x_breaks, labels = x_labels) +
  coord_cartesian(ylim = c(0, 2.0)) +
  labs(title = "Raw PRNP173", x = "MOI", y = "Fraction of baseline expression") +
  theme_minimal(base_size = 13) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", hjust = 0.5))

p2 <- ggplot() +
  geom_point(data = all_profiles,
             aes(x = logdose, y = frac_norm, alpha = alpha),
             color = "firebrick3", size = 2) +
  geom_point(data = prnp_profile,
             aes(x = logdose, y = frac_norm),
             color = "steelblue", size = 4) +
  geom_line(data = ot_curve_norm, aes(x = logdose, y = frac),
            color = "red3", linewidth = 1.5) +
  geom_line(data = prnp_curve_norm, aes(x = logdose, y = frac),
            color = "steelblue", linewidth = 1.5) +
  scale_alpha_identity() +
  geom_hline(yintercept = 1, linetype = "dotted", alpha = 0.5) +
  scale_x_continuous(breaks = x_breaks, labels = x_labels) +
  coord_cartesian(ylim = c(0, 2.0)) +
  labs(title = "Reference-normalized (PRNP173 / PRNP183)", x = "MOI", y = NULL) +
  theme_minimal(base_size = 13) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", hjust = 0.5))

p_combined <- p1 + p2 +
  plot_annotation(
    title = "CHARM off-target dose-response",
    subtitle = sprintf("Blue = PRNP | Red = off-targets (n=%d, opacity = shrunk coef / PRNP coef) | Curves = NLS 3PL",
                       n_offtarget),
    theme = theme(
      plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
      plot.subtitle = element_text(size = 11, hjust = 0.5, color = "grey30")
    )
  )

ggsave("benchmark/fig_charm_dose_response.png", p_combined,
       width = 14, height = 6, dpi = 200)
cat("Saved: benchmark/fig_charm_dose_response.png\n")
