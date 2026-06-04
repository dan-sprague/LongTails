#!/usr/bin/env Rscript
# Export DESeq2 fitType="glmGamPoi" dispersions on the `hard` scenario for comparison.
# Usage: Rscript benchmark/validate/glmgampoi_validate.R   (after run_deseq2_validate.R hard)
suppressPackageStartupMessages({library(DESeq2); library(glmGamPoi)})
d <- "benchmark/validate/hard"
cnt <- as.matrix(read.csv(file.path(d, "counts.csv"), check.names = FALSE, row.names = 1))
storage.mode(cnt) <- "integer"
col <- read.csv(file.path(d, "coldata.csv")); col$condition <- factor(col$condition)
dds <- DESeqDataSetFromMatrix(cnt, col, ~ condition)
dds <- estimateSizeFactors(dds)
dds <- estimateDispersions(dds, fitType = "glmGamPoi", quiet = TRUE)
write.csv(data.frame(gene_id = rownames(dds),
                     baseMean = mcols(dds)$baseMean,
                     dispGeneEst = mcols(dds)$dispGeneEst,
                     dispFit = mcols(dds)$dispFit,
                     dispersion = dispersions(dds)),
          file.path(d, "deseq2_glmgampoi.csv"), row.names = FALSE)
cat(sprintf("glmGamPoi: %d genes, median dispersion=%.4f\n",
            nrow(dds), median(dispersions(dds), na.rm = TRUE)))
