#!/usr/bin/env Rscript
# Figure: NMF-derived dose-response factors from PRNP183
# Shows CHARM (PRNP) shape vs two toxicity components learned from 183

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))
suppressMessages(library(patchwork))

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
unique_mois <- sort(unique(lut_filt$MOI))
n_doses <- length(unique_mois)
logdoses <- log2(unique_mois + 1)
x_breaks <- logdoses
x_labels <- c("0", "0.5k", "2k", "8k", "32k", "128k")

idx_173 <- which(lut_filt$construct == "PRNP173")
idx_183 <- which(lut_filt$construct == "PRNP183")

# DESeq2 on 183 for size factors + LRT
count_183 <- count_mat[, idx_183]
colnames(count_183) <- paste0("R", seq_len(ncol(count_183)))
lut_183 <- lut_filt[idx_183, ]

dds_183 <- DESeqDataSetFromMatrix(count_183,
  data.frame(dose = factor(lut_183$MOI), row.names = colnames(count_183)), ~ dose)
keep <- rowSums(counts(dds_183) >= 10) >= 6
dds_183 <- dds_183[keep, ]
dds_183 <- estimateSizeFactors(dds_183)
dds_183 <- DESeq(dds_183, test = "LRT", reduced = ~ 1, quiet = TRUE)
res_183 <- results(dds_183)
nc_183 <- counts(dds_183, normalized = TRUE)

sig_idx <- which(res_183$padj < 0.05)
sig_ids <- rownames(res_183)[sig_idx]

# Build |log2 FC| matrix for NMF
fc_mat <- matrix(NA, length(sig_ids), n_doses)
directions <- numeric(length(sig_ids))
for (gi in seq_along(sig_ids)) {
  gid <- sig_ids[gi]
  baseline <- max(mean(nc_183[gid, lut_183$MOI == 0]), 0.5)
  for (di in seq_along(unique_mois)) {
    fc_mat[gi, di] <- abs(log2(max(mean(nc_183[gid, lut_183$MOI == unique_mois[di]]) / baseline, 0.01)))
  }
  directions[gi] <- sign(log2(max(mean(nc_183[gid, lut_183$MOI == 128000]) / baseline, 0.01)))
}

# NMF rank 2
set.seed(42)
K <- 2
n_g <- nrow(fc_mat)
W <- matrix(abs(rnorm(n_g * K)), n_g, K)
H <- matrix(abs(rnorm(K * n_doses)), K, n_doses)

for (iter in 1:500) {
  H <- H * (t(W) %*% fc_mat) / (t(W) %*% W %*% H + 1e-10)
  W <- W * (fc_mat %*% t(H)) / (W %*% H %*% t(H) + 1e-10)
}

for (k in 1:K) {
  s <- max(H[k, ])
  H[k, ] <- H[k, ] / s
  W[, k] <- W[, k] * s
}

# Ensure Factor 1 = 128k-dominant, Factor 2 = 32k-dominant
if (which.max(H[1, ]) != 6) {
  H <- H[c(2, 1), ]
  W <- W[, c(2, 1)]
}

# PRNP shape (reference-normalized)
prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]
dds_all <- DESeqDataSetFromMatrix(count_mat,
  data.frame(x = rep(1, ncol(count_mat)), row.names = colnames(count_mat)), ~ 1)
dds_all <- estimateSizeFactors(dds_all)
nc_all <- counts(dds_all, normalized = TRUE)

prnp_frac <- numeric(n_doses)
for (di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  act <- nc_all[prnp_id, idx_173[lut_filt$MOI[idx_173] == d]]
  ref <- nc_all[prnp_id, idx_183[lut_filt$MOI[idx_183] == d]]
  prnp_frac[di] <- mean(act) / max(mean(ref), 0.5)
}
prnp_frac <- prnp_frac / prnp_frac[1]
prnp_deviation <- abs(1 - prnp_frac)
prnp_shape_norm <- prnp_deviation / max(prnp_deviation)

# ══════════════════════════════════════════════════════════════════════════════
# Panel A: The three shapes
# ══════════════════════════════════════════════════════════════════════════════

shapes_df <- bind_rows(
  tibble(logdose = logdoses, value = prnp_shape_norm,
         shape = "CHARM (from PRNP)", type = "CHARM"),
  tibble(logdose = logdoses, value = H[1, ] / max(H[1, ]),
         shape = "Tox Factor 1: 128k", type = "Tox"),
  tibble(logdose = logdoses, value = H[2, ] / max(H[2, ]),
         shape = "Tox Factor 2: 32k", type = "Tox")
)

pA <- ggplot(shapes_df, aes(x = logdose, y = value, color = shape, linewidth = shape)) +
  geom_line() +
  geom_point(size = 3) +
  scale_color_manual(values = c("CHARM (from PRNP)" = "steelblue",
                                "Tox Factor 1: 128k" = "firebrick3",
                                "Tox Factor 2: 32k" = "darkorange")) +
  scale_linewidth_manual(values = c("CHARM (from PRNP)" = 1.5,
                                    "Tox Factor 1: 128k" = 1.2,
                                    "Tox Factor 2: 32k" = 1.2)) +
  scale_x_continuous(breaks = x_breaks, labels = x_labels) +
  scale_y_continuous(limits = c(0, 1.05)) +
  labs(title = "A. Dose-response shapes",
       subtitle = "CHARM from PRNP | Toxicity factors from NMF on PRNP183",
       x = "MOI", y = "Normalized effect magnitude",
       color = NULL, linewidth = NULL) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "bottom", plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank())

# ══════════════════════════════════════════════════════════════════════════════
# Panel B: Per-gene NMF weights (W matrix) — which genes load on which factor
# ══════════════════════════════════════════════════════════════════════════════

gene_weights <- tibble(
  gene_id = sig_ids,
  gene = gene_display[sig_ids],
  w_128k = W[, 1],
  w_32k = W[, 2],
  direction = directions,
  dominant = ifelse(W[, 1] > W[, 2], "128k-dominant", "32k-dominant")
)

pB <- ggplot(gene_weights, aes(x = w_128k, y = w_32k, color = dominant)) +
  geom_point(alpha = 0.6, size = 2) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", alpha = 0.3) +
  scale_color_manual(values = c("128k-dominant" = "firebrick3",
                                "32k-dominant" = "darkorange")) +
  labs(title = "B. Per-gene toxicity weights",
       subtitle = sprintf("NMF on %d dose-responsive genes in PRNP183", length(sig_ids)),
       x = "Weight on 128k factor", y = "Weight on 32k factor",
       color = NULL) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "bottom", plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank())

# ══════════════════════════════════════════════════════════════════════════════
# Panel C: Example gene profiles — one from each class
# ══════════════════════════════════════════════════════════════════════════════

# Top 128k gene, top 32k gene, and PRNP
top_128k_gid <- gene_weights %>% arrange(desc(w_128k)) %>% pull(gene_id) %>% `[`(1)
top_128k_name <- gene_weights %>% arrange(desc(w_128k)) %>% pull(gene) %>% `[`(1)
top_32k_gid <- gene_weights %>% arrange(desc(w_32k)) %>% pull(gene_id) %>% `[`(1)
top_32k_name <- gene_weights %>% arrange(desc(w_32k)) %>% pull(gene) %>% `[`(1)

example_list <- list(
  list(name = "PRNP", gid = prnp_id),
  list(name = top_128k_name, gid = top_128k_gid),
  list(name = top_32k_name, gid = top_32k_gid)
)

profiles_df <- tibble()
for (eg in example_list) {
  gid <- eg$gid
  gname <- eg$name
  if (!(gid %in% rownames(nc_all))) next

  for (di in seq_along(unique_mois)) {
    d <- unique_mois[di]
    idx_act_d <- idx_173[lut_filt$MOI[idx_173] == d]
    idx_ref_d <- idx_183[lut_filt$MOI[idx_183] == d]
    idx_act_0 <- idx_173[lut_filt$MOI[idx_173] == 0]
    idx_ref_0 <- idx_183[lut_filt$MOI[idx_183] == 0]

    ref_val <- mean(nc_all[gid, idx_ref_d]) / max(mean(nc_all[gid, idx_ref_0]), 0.5)
    act_val <- mean(nc_all[gid, idx_act_d]) / max(mean(nc_all[gid, idx_act_0]), 0.5)

    profiles_df <- bind_rows(profiles_df,
      tibble(logdose = logdoses[di], frac = ref_val, gene = gname, construct = "PRNP183"),
      tibble(logdose = logdoses[di], frac = act_val, gene = gname, construct = "PRNP173")
    )
  }
}

profiles_df$gene <- factor(profiles_df$gene, levels = sapply(example_list, `[[`, "name"))

pC <- ggplot(profiles_df, aes(x = logdose, y = frac, color = construct)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2.5) +
  geom_hline(yintercept = 1, linetype = "dotted", alpha = 0.3) +
  facet_wrap(~ gene, scales = "free_y", ncol = 3) +
  scale_color_manual(values = c("PRNP173" = "steelblue", "PRNP183" = "grey50")) +
  scale_x_continuous(breaks = x_breaks, labels = x_labels) +
  labs(title = "C. Example dose-response profiles",
       subtitle = "CHARM target (PRNP) vs two toxicity patterns (183 shown in grey)",
       x = "MOI", y = "Fraction of baseline",
       color = NULL) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "bottom", plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        strip.text = element_text(face = "bold"))

# ══════════════════════════════════════════════════════════════════════════════
# Combine
# ══════════════════════════════════════════════════════════════════════════════

p <- (pA | pB) / pC +
  plot_annotation(
    title = "Dose-response kinetics: CHARM vs toxicity components",
    subtitle = "NMF on PRNP183 dose-responsive genes reveals two distinct toxicity patterns (32k and 128k onset)",
    theme = theme(
      plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
      plot.subtitle = element_text(size = 11, hjust = 0.5, color = "grey30")
    )
  )

ggsave("benchmark/fig_nmf_183_shapes.png", p, width = 16, height = 10, dpi = 200)
cat("Saved: benchmark/fig_nmf_183_shapes.png\n")
