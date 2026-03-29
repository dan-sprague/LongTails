#!/usr/bin/env Rscript
# Plot NMF factors: per-gene traces with opacity = softmax(loading)

suppressMessages({library(DESeq2); library(tidyverse); library(NMF)})

# ── Rerun NMF pipeline ───────────────────────────────────────────────────────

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

# VST FC relative to dose-0
base_173 <- rowMeans(nc[,idx_173[lut_173$MOI==0],drop=FALSE])
base_183 <- rowMeans(nc[,idx_183[lut_183$MOI==0],drop=FALSE])
fc_173 <- fc_183 <- matrix(0, nrow(nc), n_doses)
rownames(fc_173) <- rownames(fc_183) <- rownames(nc)
for(di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  fc_173[,di] <- rowMeans(nc[,idx_173[lut_173$MOI==d],drop=FALSE]) - base_173
  fc_183[,di] <- rowMeans(nc[,idx_183[lut_183$MOI==d],drop=FALSE]) - base_183
}

use_doses <- 2:n_doses
nmf_mat <- cbind(pmax(fc_173[,use_doses],0), pmax(-fc_173[,use_doses],0),
                 pmax(fc_183[,use_doses],0), pmax(-fc_183[,use_doses],0))
rownames(nmf_mat) <- rownames(nc)
nmf_mat <- nmf_mat[apply(nmf_mat,1,max) > 0.1, ]

set.seed(42)
res <- nmf(nmf_mat, rank=4, method="brunet", nrun=10, seed=42)
W <- basis(res)

cat(sprintf("NMF: %d genes × 4 factors\n", nrow(W)))

# ── Build per-gene dose-mean traces ──────────────────────────────────────────

TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")
factor_names <- c("Factor 1: 173-UP", "Factor 2: CHARM",
                  "Factor 3: 183-DOWN", "Factor 4: 183-UP")

all_traces <- tibble()

for (k in 1:4) {
  loadings <- W[, k]

  # Softmax weights
  sm_weights <- exp(loadings) / sum(exp(loadings))

  for (gi in seq_along(loadings)) {
    gid <- rownames(W)[gi]
    w <- sm_weights[gi]
    if (w < 1e-6) next  # skip negligible

    gname <- ifelse(is.na(gene_display[gid]), gid, gene_display[gid])
    row_idx <- which(rownames(nc) == gid)
    is_tp <- gname %in% TPS

    for (di in seq_along(unique_mois)) {
      d <- unique_mois[di]
      ref_idx_d <- idx_183[lut_183$MOI == d]
      act_idx_d <- idx_173[lut_173$MOI == d]
      ref_mean <- mean(nc[row_idx, ref_idx_d])
      act_mean <- mean(nc[row_idx, act_idx_d])
      vst_diff <- act_mean - ref_mean

      all_traces <- bind_rows(all_traces, tibble(
        logdose = log2(d + 1),
        MOI = d,
        vst_diff = vst_diff,
        gene = gname,
        factor = factor_names[k],
        alpha = w,
        is_tp = is_tp,
        loading = loadings[gi]
      ))
    }
  }
}

# ── Plot ──────────────────────────────────────────────────────────────────────

# For each factor, show ALL gene traces with opacity = softmax weight
# TPs highlighted in red

p <- ggplot() +
  # All gene traces, opacity = softmax weight
  geom_line(data = all_traces %>% filter(!is_tp),
            aes(x = logdose, y = vst_diff, group = gene, alpha = alpha),
            color = "steelblue", linewidth = 0.4) +
  # TP traces on top in red, full opacity
  geom_line(data = all_traces %>% filter(is_tp),
            aes(x = logdose, y = vst_diff, group = gene),
            color = "red", linewidth = 1.2, alpha = 0.8) +
  # TP labels at rightmost point
  geom_text(data = all_traces %>% filter(is_tp, logdose == max(logdose)),
            aes(x = logdose + 0.3, y = vst_diff, label = gene),
            color = "red", size = 3, hjust = 0) +
  # Zero line
  geom_hline(yintercept = 0, linetype = "dashed", alpha = 0.3) +
  facet_wrap(~ factor, scales = "free_y", ncol = 2) +
  scale_alpha_identity() +
  scale_x_continuous(
    breaks = log2(c(0, 500, 2000, 8000, 32000, 128000) + 1),
    labels = c("0", "0.5k", "2k", "8k", "32k", "128k")
  ) +
  labs(
    title = "NMF Factor Dose-Response Profiles",
    subtitle = "Line opacity = softmax(NMF loading) | Red = known CHARM off-targets",
    x = "MOI",
    y = "VST difference (PRNP173 - PRNP183)"
  ) +
  theme_minimal(base_size = 13) +
  theme(strip.text = element_text(face = "bold", size = 12),
        panel.grid.minor = element_blank()) +
  coord_cartesian(clip = "off")

ggsave("benchmark/nmf_factor_curves.png", p, width = 14, height = 10, dpi = 150)
cat("Saved: benchmark/nmf_factor_curves.png\n")

# ── Second plot: raw 173 and 183 profiles per factor ──────────────────────────

raw_traces <- tibble()

for (k in 1:4) {
  loadings <- W[, k]
  sm_weights <- exp(loadings) / sum(exp(loadings))

  for (gi in seq_along(loadings)) {
    gid <- rownames(W)[gi]
    w <- sm_weights[gi]
    if (w < 1e-6) next

    gname <- ifelse(is.na(gene_display[gid]), gid, gene_display[gid])
    row_idx <- which(rownames(nc) == gid)
    is_tp <- gname %in% TPS

    for (di in seq_along(unique_mois)) {
      d <- unique_mois[di]
      act_mean <- mean(nc[row_idx, idx_173[lut_173$MOI == d]])
      ref_mean <- mean(nc[row_idx, idx_183[lut_183$MOI == d]])

      # Normalize to dose-0 within each construct
      act_base <- mean(nc[row_idx, idx_173[lut_173$MOI == 0]])
      ref_base <- mean(nc[row_idx, idx_183[lut_183$MOI == 0]])

      raw_traces <- bind_rows(raw_traces, tibble(
        logdose = log2(d + 1),
        fc_173 = act_mean - act_base,
        fc_183 = ref_mean - ref_base,
        gene = gname,
        factor = factor_names[k],
        alpha = w,
        is_tp = is_tp
      ))
    }
  }
}

# Pivot to long format for faceting by construct
raw_long <- raw_traces %>%
  pivot_longer(cols = c(fc_173, fc_183),
               names_to = "construct",
               values_to = "vst_fc") %>%
  mutate(construct = ifelse(construct == "fc_173", "PRNP173", "PRNP183"))

p2 <- ggplot() +
  geom_line(data = raw_long %>% filter(!is_tp),
            aes(x = logdose, y = vst_fc, group = interaction(gene, construct),
                alpha = alpha, color = construct),
            linewidth = 0.3) +
  geom_line(data = raw_long %>% filter(is_tp),
            aes(x = logdose, y = vst_fc, group = interaction(gene, construct),
                color = construct),
            linewidth = 1, alpha = 0.8, linetype = "solid") +
  geom_hline(yintercept = 0, linetype = "dashed", alpha = 0.3) +
  facet_wrap(~ factor, scales = "free_y", ncol = 2) +
  scale_alpha_identity() +
  scale_color_manual(values = c("PRNP173" = "steelblue", "PRNP183" = "coral"),
                     name = "Construct") +
  scale_x_continuous(
    breaks = log2(c(0, 500, 2000, 8000, 32000, 128000) + 1),
    labels = c("0", "0.5k", "2k", "8k", "32k", "128k")
  ) +
  labs(
    title = "NMF Factor Profiles: Both Constructs",
    subtitle = "Opacity = softmax(NMF loading) | Blue = PRNP173, Red = PRNP183",
    x = "MOI",
    y = "VST fold change (vs dose 0)"
  ) +
  theme_minimal(base_size = 13) +
  theme(strip.text = element_text(face = "bold", size = 12),
        legend.position = "bottom",
        panel.grid.minor = element_blank())

ggsave("benchmark/nmf_factor_both_constructs.png", p2, width = 14, height = 10, dpi = 150)
cat("Saved: benchmark/nmf_factor_both_constructs.png\n")
