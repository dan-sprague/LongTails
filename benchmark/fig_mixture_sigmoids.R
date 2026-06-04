#!/usr/bin/env Rscript
# Individual sigmoid traces for CHARM hits (PIP >= 0.99)
# Each gene gets its own NLS sigmoid fit + raw dose points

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

# ══════════════════════════════════════════════════════════════════════════════
# Get PIP >= 0.99 genes from Julia
# ══════════════════════════════════════════════════════════════════════════════

cat("Running Julia mixture model...\n")
julia_out <- system2("julia", c("--threads=auto", "benchmark/charm_mixture.jl"),
                     stdout = TRUE, stderr = TRUE)

charm_genes <- c()
charm_pips <- c()
charm_betas <- c()
in_section <- FALSE
for (line in julia_out) {
  if (grepl("TOP CHARM CANDIDATES", line)) in_section <- TRUE
  if (grepl("TOP TOXICITY", line)) in_section <- FALSE
  if (in_section && grepl("^\\d+", trimws(line))) {
    parts <- strsplit(trimws(line), "\\s+")[[1]]
    if (length(parts) >= 7) {
      gene <- parts[2]
      pip <- as.numeric(parts[3])
      beta <- as.numeric(parts[6])
      if (!is.na(pip) && pip >= 0.99 && gene != "" && gene != "NA") {
        charm_genes <- c(charm_genes, gene)
        charm_pips <- c(charm_pips, pip)
        charm_betas <- c(charm_betas, beta)
      }
    }
  }
}
cat(sprintf("Genes with PIP >= 0.99: %d\n", length(charm_genes)))

# ══════════════════════════════════════════════════════════════════════════════
# Build profiles and fit per-gene sigmoids
# ══════════════════════════════════════════════════════════════════════════════

logdose_seq <- seq(0, log2(128001), length.out = 200)

all_points <- tibble()
all_curves <- tibble()

for (i in seq_along(charm_genes)) {
  gene <- charm_genes[i]
  gid <- expr_raw$gene_id[which(expr_raw$gene_name == gene)[1]]
  if (is.na(gid) || !(gid %in% rownames(nc))) next

  # Reference-normalized dose profile
  baseline_act <- max(mean(nc[gid, idx_173[lut_173$MOI == 0]]), 1)
  baseline_ref <- max(mean(nc[gid, idx_183[lut_183$MOI == 0]]), 0.5)
  baseline_ratio <- baseline_act / baseline_ref

  frac_norm <- sapply(unique_mois, function(d) {
    act <- mean(nc[gid, idx_173[lut_173$MOI == d]])
    ref <- max(mean(nc[gid, idx_183[lut_183$MOI == d]]), 0.5)
    (act / ref) / baseline_ratio
  })

  is_prnp <- gene == "PRNP"
  color_group <- ifelse(is_prnp, "PRNP", "off-target")

  # Points
  all_points <- bind_rows(all_points, tibble(
    logdose = logdoses, frac = frac_norm, gene = gene,
    pip = charm_pips[i], beta = charm_betas[i],
    color_group = color_group
  ))

  # NLS sigmoid
  start_emax <- min(frac_norm) - 1
  mid_idx <- which.min(abs(frac_norm - (1 + start_emax/2)))
  start_ec50 <- logdoses[mid_idx]

  fit <- tryCatch(
    nls(frac ~ 1 + emax / (1 + exp(-(logdose - logec50))),
        data = data.frame(logdose = logdoses, frac = frac_norm),
        start = list(emax = start_emax, logec50 = start_ec50),
        control = nls.control(maxiter = 200, warnOnly = TRUE)),
    error = function(e) NULL)

  if (!is.null(fit)) {
    co <- coef(fit)
    curve_frac <- 1 + co["emax"] / (1 + exp(-(logdose_seq - co["logec50"])))
    all_curves <- bind_rows(all_curves, tibble(
      logdose = logdose_seq, frac = curve_frac, gene = gene,
      pip = charm_pips[i], beta = charm_betas[i],
      ec50_moi = 2^co["logec50"] - 1,
      emax = co["emax"],
      color_group = color_group
    ))
  }
}

cat(sprintf("Sigmoids fit: %d\n", length(unique(all_curves$gene))))

# ══════════════════════════════════════════════════════════════════════════════
# Export data for Julia plotting
# ══════════════════════════════════════════════════════════════════════════════

# 1. Normalized count matrices (genes × samples) for each construct
nc_173 <- nc[, idx_173]
nc_183 <- nc[, idx_183]

# Gene metadata
gene_meta <- tibble(
  gene_id = expr_raw$gene_id,
  gene_name = expr_raw$gene_name
)
write_csv(gene_meta, "benchmark/export_gene_meta.csv")

# Sample metadata for each construct
meta_173 <- lut_173 %>% select(num, construct, MOI, batch)
meta_183 <- lut_183 %>% select(num, construct, MOI, batch)
write_csv(meta_173, "benchmark/export_meta_173.csv")
write_csv(meta_183, "benchmark/export_meta_183.csv")

# Normalized counts as CSVs (gene_id as first column, samples as columns)
nc_173_df <- as_tibble(nc_173, .name_repair = "minimal")
colnames(nc_173_df) <- paste0("S", meta_173$num)
nc_173_df <- bind_cols(tibble(gene_id = expr_raw$gene_id), nc_173_df)
write_csv(nc_173_df, "benchmark/export_nc_173.csv")

nc_183_df <- as_tibble(nc_183, .name_repair = "minimal")
colnames(nc_183_df) <- paste0("S", meta_183$num)
nc_183_df <- bind_cols(tibble(gene_id = expr_raw$gene_id), nc_183_df)
write_csv(nc_183_df, "benchmark/export_nc_183.csv")

cat(sprintf("Exported: nc_173 (%d genes × %d samples), nc_183 (%d genes × %d samples)\n",
            nrow(nc_173_df), ncol(nc_173_df) - 1, nrow(nc_183_df), ncol(nc_183_df) - 1))

# 2. Pre-computed sigmoid data (points + curves)
write_csv(all_points, "benchmark/sigmoid_points.csv")
write_csv(all_curves, "benchmark/sigmoid_curves.csv")
cat(sprintf("Exported: sigmoid_points.csv (%d rows), sigmoid_curves.csv (%d rows)\n",
            nrow(all_points), nrow(all_curves)))

# ══════════════════════════════════════════════════════════════════════════════
# Plot
# ══════════════════════════════════════════════════════════════════════════════

# Opacity by |beta| relative to PRNP
prnp_beta <- abs(charm_betas[charm_genes == "PRNP"])
if (length(prnp_beta) == 0) prnp_beta <- 2.0

all_curves <- all_curves %>%
  mutate(alpha = ifelse(color_group == "PRNP", 1.0,
                        pmin(abs(beta) / prnp_beta, 1) * 0.7 + 0.1))

all_points <- all_points %>%
  mutate(alpha = ifelse(color_group == "PRNP", 1.0,
                        pmin(abs(beta) / prnp_beta, 1) * 0.7 + 0.1))

# Separate PRNP for layering
prnp_curves <- all_curves %>% filter(color_group == "PRNP")
prnp_points <- all_points %>% filter(color_group == "PRNP")
ot_curves <- all_curves %>% filter(color_group != "PRNP")
ot_points <- all_points %>% filter(color_group != "PRNP")

n_ot <- length(unique(ot_curves$gene))

p <- ggplot() +
  # Off-target sigmoids (thin, opacity by beta)
  geom_line(data = ot_curves,
            aes(x = logdose, y = frac, group = gene, alpha = alpha),
            color = "firebrick3", linewidth = 0.6) +
  # Off-target points
  geom_point(data = ot_points,
             aes(x = logdose, y = frac, alpha = alpha),
             color = "firebrick3", size = 1.5) +
  # PRNP sigmoid (thick blue)
  geom_line(data = prnp_curves,
            aes(x = logdose, y = frac),
            color = "steelblue", linewidth = 1.8) +
  # PRNP points
  geom_point(data = prnp_points,
             aes(x = logdose, y = frac),
             color = "steelblue", size = 4) +
  scale_alpha_identity() +
  geom_hline(yintercept = 1, linetype = "dotted", alpha = 0.5) +
  scale_x_continuous(breaks = x_breaks, labels = x_labels) +
  coord_cartesian(ylim = c(0, 1.5)) +
  labs(title = "CHARM off-target dose-response (reference-normalized)",
       subtitle = sprintf("Blue = PRNP | Red = off-targets (n=%d, PIP ≥ 0.99) | Each gene has its own NLS sigmoid",
                          n_ot),
       x = "MOI", y = "Fraction of baseline expression") +
  theme_minimal(base_size = 14) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
        plot.subtitle = element_text(size = 11, hjust = 0.5, color = "grey30"))

ggsave("benchmark/fig_mixture_sigmoids.png", p, width = 12, height = 7, dpi = 200)
cat("Saved: benchmark/fig_mixture_sigmoids.png\n")
