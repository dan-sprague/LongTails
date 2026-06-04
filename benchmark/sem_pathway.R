#!/usr/bin/env Rscript
# SEM: identify the mediator between PRNP and inflammatory off-targets
# Uses dose-response data as observations, KEGG/Reactome network as structure

suppressMessages(library(tidyverse))
suppressMessages(library(lavaan))

# ══════════════════════════════════════════════════════════════════════════════
# Load expression data (DESeq2-normalized from R exports)
# ══════════════════════════════════════════════════════════════════════════════

nc_173 <- read_csv("benchmark/export_nc_173.csv", show_col_types = FALSE)
nc_183 <- read_csv("benchmark/export_nc_183.csv", show_col_types = FALSE)
meta_173 <- read_csv("benchmark/export_meta_173.csv", show_col_types = FALSE)
meta_183 <- read_csv("benchmark/export_meta_183.csv", show_col_types = FALSE)
gene_meta <- read_csv("benchmark/export_gene_meta.csv", show_col_types = FALSE)

gene_names <- gene_meta$gene_name

# Build sample-level data frame: each row = one sample
# Columns = gene expression values (log2 normalized counts)

# Off-target genes
off_targets <- c("CXCL6", "CXCL1", "IL1B", "C3", "TFPI2", "NFKBIA",
                 "CXCL2", "SOD2", "TGM2", "POU2F2")

# Candidate mediators (PrP interactors / NF-kB pathway)
mediators <- c("FYN", "STIP1", "CAV1", "LRP1", "FLOT1",
               "NFKB1", "NFKB2", "RELA", "RELB",
               "RIPK2", "TRAF6", "IRAK1", "IRAK4",
               "MYD88", "IKBKB", "CHUK", "IKBKG",
               "TNFRSF1A", "TLR4", "GRN", "CDC42", "RAC1",
               "MAP3K7", "TRAF2", "CASP3", "CASP8")

all_genes <- unique(c("PRNP", mediators, off_targets))

# Get gene indices
gene_idx <- setNames(match(all_genes, gene_names), all_genes)
found <- !is.na(gene_idx)
cat(sprintf("Found %d / %d genes in expression matrix\n",
            sum(found), length(all_genes)))
all_genes <- all_genes[found]
gene_idx <- gene_idx[found]

# Extract expression matrix for these genes (samples × genes)
# Combine 173 and 183 samples
nc_173_mat <- as.matrix(nc_173[gene_idx, -1])  # genes × samples
nc_183_mat <- as.matrix(nc_183[gene_idx, -1])

# Transpose to samples × genes, log2 transform
expr_173 <- t(log2(nc_173_mat + 1))
expr_183 <- t(log2(nc_183_mat + 1))
colnames(expr_173) <- colnames(expr_183) <- all_genes

# Build data frame with construct label and dose
df_173 <- as.data.frame(expr_173) %>%
  mutate(construct = "CHARM", dose = meta_173$MOI, logdose = log2(meta_173$MOI + 1))
df_183 <- as.data.frame(expr_183) %>%
  mutate(construct = "AAV", dose = meta_183$MOI, logdose = log2(meta_183$MOI + 1))

df <- bind_rows(df_173, df_183)
# Standardize gene columns for SEM
for (g in all_genes) {
  df[[g]] <- scale(df[[g]])[, 1]
}

cat(sprintf("Data: %d samples × %d genes\n", nrow(df), length(all_genes)))

# ══════════════════════════════════════════════════════════════════════════════
# Test each mediator: PRNP → mediator → off-target composite
# ══════════════════════════════════════════════════════════════════════════════

# Create composite inflammatory score (mean of off-targets)
ot_in_data <- intersect(off_targets, all_genes)
df$INFLAM <- rowMeans(df[, ot_in_data])

results <- tibble()

for (med in intersect(mediators, all_genes)) {
  # SEM: PRNP → mediator → INFLAM, plus direct PRNP → INFLAM
  model_spec <- sprintf('
    %s ~ a * PRNP
    INFLAM ~ b * %s + c * PRNP
    # Indirect effect
    indirect := a * b
    # Total effect
    total := a * b + c
  ', med, med)

  fit <- tryCatch(
    sem(model_spec, data = df, se = "bootstrap", bootstrap = 200,
        warn = FALSE),
    error = function(e) NULL
  )

  if (is.null(fit)) next

  pe <- parameterEstimates(fit, boot.ci.type = "perc")

  # Extract indirect effect
  ind <- pe[pe$label == "indirect", ]
  dir <- pe[pe$label == "c", ]
  a_est <- pe[pe$label == "a", ]
  b_est <- pe[pe$label == "b", ]

  if (nrow(ind) == 0) next

  results <- bind_rows(results, tibble(
    mediator = med,
    a_PRNP_to_med = a_est$est,
    a_pval = a_est$pvalue,
    b_med_to_inflam = b_est$est,
    b_pval = b_est$pvalue,
    indirect_effect = ind$est,
    indirect_ci_lo = ind$ci.lower,
    indirect_ci_hi = ind$ci.upper,
    indirect_pval = ind$pvalue,
    direct_effect = dir$est,
    proportion_mediated = abs(ind$est) / (abs(ind$est) + abs(dir$est))
  ))
}

# ══════════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════════

results <- results %>% arrange(indirect_pval)

cat("\n══ SEM Mediation Analysis: PRNP → ? → Inflammatory ══\n")
cat(sprintf("%-12s %8s %8s %8s %8s %10s %8s\n",
            "Mediator", "a(P→M)", "b(M→F)", "indirect", "p_indir", "CI", "prop_med"))
cat(paste(rep("-", 80), collapse = ""), "\n")

for (i in 1:nrow(results)) {
  r <- results[i, ]
  cat(sprintf("%-12s %8.3f %8.3f %8.3f %8.4f [%5.2f,%5.2f] %7.1f%%\n",
              r$mediator, r$a_PRNP_to_med, r$b_med_to_inflam,
              r$indirect_effect, r$indirect_pval,
              r$indirect_ci_lo, r$indirect_ci_hi,
              r$proportion_mediated * 100))
}

# Save results
write_csv(results, "benchmark/sem_mediation_results.csv")
cat("\nSaved: benchmark/sem_mediation_results.csv\n")
