#!/usr/bin/env Rscript
# Debug: why does the Wald test at 32k find nothing?

suppressMessages(library(DESeq2))
suppressMessages(library(tidyverse))

# Reuse data loading from charm_pipeline.R
source("benchmark/charm_pipeline.R")

# norm_counts, lut_filt, idx_173, idx_183, lut_173, lut_183 are now available

prnp_id <- expr_raw$gene_id[which(expr_raw$gene_name == "PRNP")[1]]

# Check raw PRNP counts at 0k and 32k
cat("\nPRNP normalized counts:\n")
nc <- counts(dds, normalized = TRUE)
for (d in c(0, 32000)) {
  act <- nc[prnp_id, lut_filt$construct == "PRNP173" & lut_filt$MOI == d]
  ref <- nc[prnp_id, lut_filt$construct == "PRNP183" & lut_filt$MOI == d]
  cat(sprintf("  %5dk: 173 = %s  |  183 = %s  |  FC = %.3f\n",
              d/1000,
              paste(round(act), collapse=","),
              paste(round(ref), collapse=","),
              mean(act)/mean(ref)))
}

# Subset to 0k + 32k
wald_samples <- which(lut_filt$MOI %in% c(0, 32000))
cat(sprintf("\nWald samples: %d\n", length(wald_samples)))
cat("Per group:\n")
print(table(lut_filt$construct[wald_samples], lut_filt$MOI[wald_samples]))

count_mat_wald <- counts(dds)[, wald_samples]
colnames(count_mat_wald) <- paste0("W", 1:ncol(count_mat_wald))

col_data_wald <- data.frame(
  construct = factor(lut_filt$construct[wald_samples], levels = c("PRNP183", "PRNP173")),
  dose = factor(lut_filt$MOI[wald_samples]),
  row.names = colnames(count_mat_wald)
)

# Three designs
cat("\n── ~ construct (averages 0k and 32k) ──\n")
dds1 <- DESeqDataSetFromMatrix(count_mat_wald, col_data_wald, ~ construct)
dds1 <- dds1[rowSums(counts(dds1) >= 10) >= 4, ]
dds1 <- DESeq(dds1, quiet = TRUE)
r1 <- results(dds1, contrast = c("construct", "PRNP173", "PRNP183"))
cat(sprintf("PRNP: lfc=%.4f pval=%.2e padj=%.2e\n",
            r1[prnp_id,"log2FoldChange"], r1[prnp_id,"pvalue"], r1[prnp_id,"padj"]))
cat(sprintf("FDR<0.05: %d\n", sum(r1$padj < 0.05, na.rm=TRUE)))

cat("\n── ~ dose + construct (controls for dose) ──\n")
dds2 <- DESeqDataSetFromMatrix(count_mat_wald, col_data_wald, ~ dose + construct)
dds2 <- dds2[rowSums(counts(dds2) >= 10) >= 4, ]
dds2 <- DESeq(dds2, quiet = TRUE)
r2 <- results(dds2, contrast = c("construct", "PRNP173", "PRNP183"))
cat(sprintf("PRNP: lfc=%.4f pval=%.2e padj=%.2e\n",
            r2[prnp_id,"log2FoldChange"], r2[prnp_id,"pvalue"], r2[prnp_id,"padj"]))
cat(sprintf("FDR<0.05: %d\n", sum(r2$padj < 0.05, na.rm=TRUE)))

cat("\n── ~ dose * construct LRT (interaction = CHARM) ──\n")
dds3 <- DESeqDataSetFromMatrix(count_mat_wald, col_data_wald, ~ dose * construct)
dds3 <- dds3[rowSums(counts(dds3) >= 10) >= 4, ]
dds3 <- DESeq(dds3, test = "LRT", reduced = ~ dose + construct, quiet = TRUE)
r3 <- results(dds3)
cat(sprintf("PRNP: stat=%.2f pval=%.2e padj=%.2e\n",
            r3[prnp_id,"stat"], r3[prnp_id,"pvalue"], r3[prnp_id,"padj"]))
cat(sprintf("FDR<0.05: %d\n", sum(r3$padj < 0.05, na.rm=TRUE)))

# Show TPs for each
TPS <- c("PRNP", "CXCL1", "CXCL6", "TFPI2", "IL1B")
cat("\n── TP comparison ──\n")
cat(sprintf("%-10s  %12s %12s %12s\n", "Gene", "~construct", "~dose+constr", "dose*constr"))
for (gene in TPS) {
  gid <- expr_raw$gene_id[which(expr_raw$gene_name == gene)[1]]
  cat(sprintf("%-10s  padj=%.2e  padj=%.2e  padj=%.2e\n",
              gene,
              r1[gid,"padj"], r2[gid,"padj"], r3[gid,"padj"]))
}
