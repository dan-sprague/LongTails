#!/usr/bin/env Rscript
# Extract DESeq2 dispersions using dose as a FACTOR (categorical)
# so that dispersion reflects replicate variance, not dose-response signal.
#
# Design: ~ batch + construct * dose_factor
# This gives each construct × dose combination its own mean,
# and dispersion is estimated from replicates within each group.

library(DESeq2)

# Load existing dds to get counts and sample info
dds_path <- file.path(dirname(getwd()), "u19_rnaseq", "data",
                       "PMJTDJ_results", "deseq2_results", "dds_continuous.rds")
cat("Loading:", dds_path, "\n")
dds_orig <- readRDS(dds_path)

# Get the metadata
meta <- as.data.frame(colData(dds_orig))
cat(sprintf("Samples: %d, Genes: %d\n", ncol(dds_orig), nrow(dds_orig)))
cat("Design columns:", paste(colnames(meta), collapse=", "), "\n")

# Make dose a factor (categorical)
meta$dose_factor <- factor(meta$log_dose)
cat("Dose levels:", paste(levels(meta$dose_factor), collapse=", "), "\n")
cat("Constructs:", paste(levels(meta$construct), collapse=", "), "\n")

# Rebuild DESeq2 object with categorical dose
dds <- DESeqDataSetFromMatrix(
  countData = counts(dds_orig),
  colData = meta,
  design = ~ batch + construct * dose_factor
)

# Filter same as original
keep <- rowSums(counts(dds)) >= 10
dds <- dds[keep, ]
cat(sprintf("Genes after filtering: %d\n", nrow(dds)))

# Estimate size factors and dispersions
cat("\nEstimating dispersions with categorical dose model...\n")
dds <- estimateSizeFactors(dds)
dds <- estimateDispersions(dds)

gene_ids <- rownames(dds)
disps <- dispersions(dds)
base_means <- rowMeans(counts(dds, normalized = TRUE))

cat(sprintf("  %d genes, %d with finite dispersion\n",
            length(gene_ids), sum(is.finite(disps))))
cat(sprintf("  dispersion: median=%.4f, mean=%.4f\n",
            median(disps, na.rm = TRUE), mean(disps, na.rm = TRUE)))
cat(sprintf("  phi (1/disp): median=%.1f, mean=%.1f\n",
            median(1/disps, na.rm = TRUE), mean(1/disps, na.rm = TRUE)))

# Compare to old (continuous) dispersions
disps_old <- dispersions(dds_orig)[keep]
cat(sprintf("\n  OLD (linear dose): median disp=%.4f, median phi=%.1f\n",
            median(disps_old, na.rm=TRUE), median(1/disps_old, na.rm=TRUE)))
cat(sprintf("  NEW (factor dose): median disp=%.4f, median phi=%.1f\n",
            median(disps, na.rm=TRUE), median(1/disps, na.rm=TRUE)))

# Gene names
gene_names_map <- readRDS(file.path(dirname(dds_path), "gene_names.rds"))

# Show PRNP
prnp_mask <- gene_names_map[gene_ids] == "PRNP" & !is.na(gene_names_map[gene_ids])
if (any(prnp_mask)) {
  idx <- which(prnp_mask)
  cat(sprintf("\nPRNP:  OLD disp=%.4f phi=%.1f  →  NEW disp=%.4f phi=%.1f  (baseMean=%.1f)\n",
              disps_old[idx], 1/disps_old[idx],
              disps[idx], 1/disps[idx], base_means[idx]))
}

# Save
df <- data.frame(
  gene_id = gene_ids,
  gene_name = gene_names_map[gene_ids],
  dispersion = disps,
  stringsAsFactors = FALSE
)

out_path <- file.path("benchmark", "pmjtdj_deseq2_dispersions.csv")
write.csv(df, out_path, row.names = FALSE)
cat(sprintf("\nSaved %d genes to %s\n", nrow(df), out_path))
