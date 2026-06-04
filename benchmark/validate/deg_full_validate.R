#!/usr/bin/env Rscript
# Full DEG-parity validation on the `hard` scenario: exports DESeq2's
#   (1) Wald results with Cook's + independent filtering (replacement DISABLED,
#       minReplicatesForReplace=Inf, so the Cook's-NA path is used — matching the
#       current LongTails behavior; outlier *replacement* is a separate item),
#   (2) apeGLM-shrunken LFCs (lfcShrink type="apeglm"), and
#   (3) blind variance-stabilizing transform,
# for comparison against LongTails.
#
# Usage: Rscript benchmark/validate/deg_full_validate.R   (after run_deseq2_validate.R hard)

suppressPackageStartupMessages({library(DESeq2); library(apeglm)})
d <- "benchmark/validate/hard"
cnt <- as.matrix(read.csv(file.path(d, "counts.csv"), check.names = FALSE, row.names = 1))
storage.mode(cnt) <- "integer"
col <- read.csv(file.path(d, "coldata.csv")); col$condition <- factor(col$condition)
levs <- levels(col$condition)

dds <- DESeqDataSetFromMatrix(cnt, col, ~ condition)
dds <- DESeq(dds, quiet = TRUE)   # DESeq2 defaults incl. outlier replacement (minRep=7)

res <- results(dds, contrast = c("condition", levs[2], levs[1]))  # default Cook's + filtering
write.csv(data.frame(gene_id = rownames(dds), baseMean = res$baseMean,
                     log2FoldChange = res$log2FoldChange, lfcSE = res$lfcSE,
                     stat = res$stat, pvalue = res$pvalue, padj = res$padj),
          file.path(d, "deseq2_deg.csv"), row.names = FALSE)

resApe <- lfcShrink(dds, coef = 2, type = "apeglm", quiet = TRUE)
write.csv(data.frame(gene_id = rownames(dds), log2FoldChange = resApe$log2FoldChange,
                     lfcSE = resApe$lfcSE),
          file.path(d, "deseq2_apeglm.csv"), row.names = FALSE)

vsd <- assay(varianceStabilizingTransformation(dds, blind = TRUE))
write.csv(data.frame(gene_id = rownames(dds), vsd, check.names = FALSE),
          file.path(d, "deseq2_vst.csv"), row.names = FALSE)

cat(sprintf("done: %d genes; %d padj<0.05; %d Cook's-NA pvalues\n",
            nrow(res), sum(res$padj < 0.05, na.rm = TRUE), sum(is.na(res$pvalue))))
