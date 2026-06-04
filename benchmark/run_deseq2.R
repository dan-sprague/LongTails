#!/usr/bin/env Rscript
#
# Run DESeq2 Wald test on simulated dose-response data.
# Compares: continuous dose LRT, pairwise Wald (max dose vs control),
# and ANOVA-style (any dose different).
#
# Usage: Rscript benchmark/run_deseq2.R
#

suppressPackageStartupMessages({
    library(DESeq2)
})

results_dir <- file.path("benchmark", "results")

# --- Load data ---
counts_df <- read.csv(file.path(results_dir, "counts.csv"), row.names = 1)
design_df <- read.csv(file.path(results_dir, "design.csv"), row.names = 1)
labels_df <- read.csv(file.path(results_dir, "true_labels.csv"))

counts_mat <- as.matrix(counts_df)
n_genes <- nrow(counts_mat)
n_samples <- ncol(counts_mat)

cat(sprintf("Loaded: %d genes × %d samples\n", n_genes, n_samples))

# =============================================================================
# Model 1: Continuous dose — LRT (does dose matter at all?)
# =============================================================================
cat("\n--- DESeq2: Continuous dose LRT ---\n")

design_df$log_dose <- design_df$log_dose

dds_cont <- DESeqDataSetFromMatrix(
    countData = counts_mat,
    colData = design_df,
    design = ~ log_dose
)

dds_cont <- DESeq(dds_cont, test = "LRT", reduced = ~ 1, quiet = TRUE)
res_lrt <- results(dds_cont)

# =============================================================================
# Model 2: Categorical dose — Wald (max dose vs control)
# =============================================================================
cat("--- DESeq2: Categorical Wald (max vs 0) ---\n")

design_df$dose_factor <- factor(design_df$MOI)
design_df$dose_factor <- relevel(design_df$dose_factor, ref = "0")

dds_cat <- DESeqDataSetFromMatrix(
    countData = counts_mat,
    colData = design_df,
    design = ~ dose_factor
)

dds_cat <- DESeq(dds_cat, quiet = TRUE)
# Wald test: highest dose vs control
max_dose <- as.character(max(design_df$MOI))
contrast_name <- paste0("dose_factor", max_dose, "_vs_0")

# Check available result names
avail <- resultsNames(dds_cat)
cat("  Available contrasts:", paste(avail, collapse = ", "), "\n")

if (contrast_name %in% avail) {
    res_wald <- results(dds_cat, name = contrast_name)
} else {
    # Try numeric contrast
    res_wald <- results(dds_cat, contrast = c("dose_factor", max_dose, "0"))
}

# =============================================================================
# Model 3: Categorical dose — LRT (any dose different from control?)
# =============================================================================
cat("--- DESeq2: Categorical LRT (any dose) ---\n")

dds_cat_lrt <- DESeq(dds_cat, test = "LRT", reduced = ~ 1, quiet = TRUE)
res_cat_lrt <- results(dds_cat_lrt)

# =============================================================================
# Compile results
# =============================================================================

out <- data.frame(
    gene = labels_df$gene,
    is_offtarget = labels_df$is_offtarget,
    true_emax = labels_df$true_emax,
    # Continuous LRT
    pval_cont_lrt = res_lrt$pvalue,
    padj_cont_lrt = res_lrt$padj,
    lfc_cont = res_lrt$log2FoldChange,
    # Wald max vs 0
    pval_wald = res_wald$pvalue,
    padj_wald = res_wald$padj,
    lfc_wald = res_wald$log2FoldChange,
    # Categorical LRT
    pval_cat_lrt = res_cat_lrt$pvalue,
    padj_cat_lrt = res_cat_lrt$padj
)

write.csv(out, file.path(results_dir, "deseq2_results.csv"), row.names = FALSE)

# =============================================================================
# Report
# =============================================================================

report_method <- function(name, pvals, padj) {
    cat(sprintf("\n%s:\n", name))
    for (thresh in c(0.05, 0.01, 0.001)) {
        sig <- !is.na(padj) & padj < thresh
        tp <- sum(sig & labels_df$is_offtarget == 1)
        fp <- sum(sig & labels_df$is_offtarget == 0)
        n_ot <- sum(labels_df$is_offtarget == 1)
        n_bg <- sum(labels_df$is_offtarget == 0)
        sens <- tp / n_ot
        spec <- 1 - fp / n_bg
        cat(sprintf("  padj < %.3f: sens=%.2f spec=%.4f (TP=%d FP=%d)\n",
                    thresh, sens, spec, tp, fp))
    }
}

report_method("Continuous dose LRT", res_lrt$pvalue, res_lrt$padj)
report_method("Wald (max dose vs control)", res_wald$pvalue, res_wald$padj)
report_method("Categorical LRT (any dose)", res_cat_lrt$pvalue, res_cat_lrt$padj)

# =============================================================================
# Export DESeq2 dispersions for comparison with LongTails estimates
# =============================================================================

# Use the categorical model's dispersions (most general)
deseq_disp <- data.frame(
    gene = rownames(counts_mat),
    baseMean = mcols(dds_cat)$baseMean,
    dispGeneEst = mcols(dds_cat)$dispGeneEst,
    dispFit = mcols(dds_cat)$dispFit,
    dispersion = mcols(dds_cat)$dispersion,
    dispMAP = mcols(dds_cat)$dispMAP
)
write.csv(deseq_disp, file.path(results_dir, "deseq2_dispersions.csv"), row.names = FALSE)

cat("\nResults saved to:", file.path(results_dir, "deseq2_results.csv"), "\n")
cat("Dispersions saved to:", file.path(results_dir, "deseq2_dispersions.csv"), "\n")
cat("Run: julia --project=. benchmark/compare.jl\n")
