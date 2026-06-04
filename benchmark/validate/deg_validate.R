#!/usr/bin/env Rscript
# DEG (Wald) validation: run the full DESeq2 Wald test on the `hard` scenario
# counts and export results() so the Julia @deg output can be compared gene-by-gene.
#
# Usage: Rscript benchmark/validate/deg_validate.R   (after run_deseq2_validate.R hard)

suppressPackageStartupMessages(library(DESeq2))
d <- "benchmark/validate/hard"
cnt <- as.matrix(read.csv(file.path(d, "counts.csv"), check.names = FALSE, row.names = 1))
storage.mode(cnt) <- "integer"
col <- read.csv(file.path(d, "coldata.csv"))
col$condition <- factor(col$condition)

dds <- DESeqDataSetFromMatrix(cnt, colData = col, design = ~ condition)
dds <- DESeq(dds, quiet = TRUE)
levs <- levels(col$condition)
res <- results(dds, contrast = c("condition", levs[2], levs[1]))  # level2 vs level1

out <- data.frame(
  gene_id        = rownames(dds),
  baseMean       = res$baseMean,
  log2FoldChange = res$log2FoldChange,
  lfcSE          = res$lfcSE,
  stat           = res$stat,
  pvalue         = res$pvalue,
  padj           = res$padj
)
write.csv(out, file.path(d, "deseq2_deg.csv"), row.names = FALSE)
cat(sprintf("DESeq2 Wald (%s vs %s): %d genes, %d with padj<0.05\n",
            levs[2], levs[1], nrow(out), sum(out$padj < 0.05, na.rm = TRUE)))
