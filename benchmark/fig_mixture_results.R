#!/usr/bin/env Rscript
# Plot CHARM mixture model results: PIP > 0.95 off-targets
# Blue = PRNP, Red = off-targets (opacity = β_charm / PRNP β_charm)
# Side by side: raw PRNP173 and reference-normalized

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))
suppressMessages(library(patchwork))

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
  mutate(MOI = case_when(moi_str == "0k" ~ 0, moi_str == "0.5k" ~ 500,
                          TRUE ~ as.numeric(gsub("k", "", moi_str)) * 1000)) %>%
  filter(construct %in% c("PRNP173", "PRNP183"))

expr_raw <- read_tsv(file.path(data_dir, "PMJTDJ_results",
                               "PMJTDJ-expression-matrix.tsv"), show_col_types = FALSE)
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

dds_sf <- DESeqDataSetFromMatrix(count_mat,
  data.frame(x = rep(1, ncol(count_mat)), row.names = colnames(count_mat)), ~ 1)
dds_sf <- estimateSizeFactors(dds_sf)
nc <- counts(dds_sf, normalized = TRUE)

unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)
logdoses <- log2(unique_mois + 1)
x_breaks <- logdoses
x_labels <- c("0", "0.5k", "2k", "8k", "32k", "128k")

idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")
lut_173 <- lut_filt[idx_173, ]
lut_183 <- lut_filt[idx_183, ]

prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]

# ══════════════════════════════════════════════════════════════════════════════
# Read mixture model results from Julia output
# Hard-code the PIP > 0.95 genes from the benchmark run
# ══════════════════════════════════════════════════════════════════════════════

# Run the Julia script and capture output
cat("Running Julia mixture model...\n")
julia_out <- system2("julia", c("--threads=auto", "benchmark/charm_mixture.jl"),
                     stdout = TRUE, stderr = TRUE)

# Parse CHARM candidates with PIP > 0.95
charm_genes <- c()
charm_betas <- c()
in_charm_section <- FALSE
for (line in julia_out) {
  if (grepl("TOP CHARM CANDIDATES", line)) in_charm_section <- TRUE
  if (grepl("TOP TOXICITY", line)) in_charm_section <- FALSE
  if (in_charm_section && grepl("^\\d+", trimws(line))) {
    parts <- strsplit(trimws(line), "\\s+")[[1]]
    if (length(parts) >= 7) {
      gene <- parts[2]
      pip <- as.numeric(parts[3])
      beta <- as.numeric(parts[6])
      if (!is.na(pip) && pip >= 0.95 && gene != "" && gene != "NA") {
        charm_genes <- c(charm_genes, gene)
        charm_betas <- c(charm_betas, beta)
      }
    }
  }
}

cat(sprintf("CHARM genes with PIP > 0.95: %d\n", length(charm_genes)))

# ══════════════════════════════════════════════════════════════════════════════
# Build dose profiles
# ══════════════════════════════════════════════════════════════════════════════

# PRNP beta for scaling opacity
prnp_beta <- charm_betas[charm_genes == "PRNP"]
if (length(prnp_beta) == 0) prnp_beta <- -2.0

build_profile <- function(gene_name) {
  gid <- expr_raw$gene_id[which(expr_raw$gene_name == gene_name)[1]]
  if (is.na(gid) || !(gid %in% rownames(nc))) return(NULL)

  baseline_act <- mean(nc[gid, idx_173[lut_173$MOI == 0]])
  baseline_ref <- mean(nc[gid, idx_183[lut_183$MOI == 0]])
  baseline_act <- max(baseline_act, 1)
  baseline_ref <- max(baseline_ref, 0.5)

  tibble(
    MOI = unique_mois,
    logdose = logdoses,
    frac_act = sapply(unique_mois, function(d) {
      mean(nc[gid, idx_173[lut_173$MOI == d]]) / baseline_act
    }),
    frac_norm = sapply(unique_mois, function(d) {
      act_mean <- mean(nc[gid, idx_173[lut_173$MOI == d]])
      ref_mean <- max(mean(nc[gid, idx_183[lut_183$MOI == d]]), 0.5)
      (act_mean / ref_mean) / (baseline_act / baseline_ref)
    })
  )
}

# PRNP
prnp_profile <- build_profile("PRNP")

# Off-targets
offtarget_genes <- charm_genes[charm_genes != "PRNP"]
offtarget_betas <- charm_betas[charm_genes != "PRNP"]

all_profiles <- tibble()
for (i in seq_along(offtarget_genes)) {
  prof <- build_profile(offtarget_genes[i])
  if (is.null(prof)) next
  alpha_val <- min(abs(offtarget_betas[i]) / abs(prnp_beta), 1)
  alpha_val <- 0.05 + 0.90 * alpha_val
  all_profiles <- bind_rows(all_profiles,
    prof %>% mutate(gene = offtarget_genes[i], alpha = alpha_val))
}

n_offtarget <- length(unique(all_profiles$gene))
cat(sprintf("Off-target profiles built: %d\n", n_offtarget))

# ══════════════════════════════════════════════════════════════════════════════
# NLS sigmoids
# ══════════════════════════════════════════════════════════════════════════════

fit_sigmoid_nls <- function(data, y_col, start_emax = -0.5, start_logec50 = 13) {
  df <- data.frame(logdose = data$logdose, y = data[[y_col]])
  tryCatch(
    nls(y ~ 1 + emax / (1 + exp(-(logdose - logec50))),
        data = df,
        start = list(emax = start_emax, logec50 = start_logec50),
        control = nls.control(maxiter = 200, warnOnly = TRUE)),
    error = function(e) NULL)
}

logdose_seq <- seq(0, log2(128001), length.out = 200)

# Weighted off-target means
wt <- setNames(abs(offtarget_betas), offtarget_genes)
wt_map <- wt[all_profiles$gene]

ot_means_act <- all_profiles %>%
  mutate(wt = wt_map) %>%
  group_by(MOI, logdose) %>%
  summarise(frac_act = weighted.mean(frac_act, wt),
            frac_norm = weighted.mean(frac_norm, wt), .groups = "drop")

prnp_nls_act <- fit_sigmoid_nls(prnp_profile, "frac_act", -0.9, 13)
prnp_nls_norm <- fit_sigmoid_nls(prnp_profile, "frac_norm", -0.9, 13)
ot_nls_act <- fit_sigmoid_nls(ot_means_act, "frac_act", -0.3, 14)
ot_nls_norm <- fit_sigmoid_nls(ot_means_act, "frac_norm", -0.5, 14)

make_curve <- function(fit) {
  if (is.null(fit)) return(tibble())
  co <- coef(fit)
  tibble(logdose = logdose_seq,
         frac = 1 + co["emax"] / (1 + exp(-(logdose_seq - co["logec50"]))))
}

# ══════════════════════════════════════════════════════════════════════════════
# Plot
# ══════════════════════════════════════════════════════════════════════════════

p1 <- ggplot() +
  geom_point(data = all_profiles,
             aes(x = logdose, y = frac_act, alpha = alpha),
             color = "firebrick3", size = 2) +
  geom_point(data = prnp_profile,
             aes(x = logdose, y = frac_act),
             color = "steelblue", size = 4) +
  { if (nrow(make_curve(ot_nls_act)) > 0)
    geom_line(data = make_curve(ot_nls_act), aes(x = logdose, y = frac),
              color = "red3", linewidth = 1.5) } +
  { if (nrow(make_curve(prnp_nls_act)) > 0)
    geom_line(data = make_curve(prnp_nls_act), aes(x = logdose, y = frac),
              color = "steelblue", linewidth = 1.5) } +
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
  { if (nrow(make_curve(ot_nls_norm)) > 0)
    geom_line(data = make_curve(ot_nls_norm), aes(x = logdose, y = frac),
              color = "red3", linewidth = 1.5) } +
  { if (nrow(make_curve(prnp_nls_norm)) > 0)
    geom_line(data = make_curve(prnp_nls_norm), aes(x = logdose, y = frac),
              color = "steelblue", linewidth = 1.5) } +
  scale_alpha_identity() +
  geom_hline(yintercept = 1, linetype = "dotted", alpha = 0.5) +
  scale_x_continuous(breaks = x_breaks, labels = x_labels) +
  coord_cartesian(ylim = c(0, 2.0)) +
  labs(title = "Reference-normalized (PRNP173 / PRNP183)", x = "MOI", y = NULL) +
  theme_minimal(base_size = 13) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", hjust = 0.5))

p <- p1 + p2 +
  plot_annotation(
    title = "CHARM off-target dose-response (3-class mixture model)",
    subtitle = sprintf("Blue = PRNP | Red = off-targets (n=%d, PIP > 0.95, opacity = |β|/|β_PRNP|) | Curves = NLS 3PL",
                       n_offtarget),
    theme = theme(
      plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
      plot.subtitle = element_text(size = 11, hjust = 0.5, color = "grey30")
    )
  )

ggsave("benchmark/fig_mixture_results.png", p, width = 14, height = 6, dpi = 200)
cat("Saved: benchmark/fig_mixture_results.png\n")
