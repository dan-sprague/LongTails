#!/usr/bin/env Rscript
# Quick inspection of NMF factors: how many genes load on 32k vs 128k?
source("benchmark/fig_nmf_183_shapes.R")

cat("\n\n== Factor Loading Summary ==\n")
cat(sprintf("Total sig genes: %d\n", nrow(gene_weights)))
cat(sprintf("128k-dominant (w_128k > w_32k): %d\n", sum(gene_weights$w_128k > gene_weights$w_32k)))
cat(sprintf("32k-dominant (w_32k > w_128k):  %d\n", sum(gene_weights$w_32k > gene_weights$w_128k)))

cat(sprintf("\nGenes with w_32k > 0.3: %d\n", sum(gene_weights$w_32k > 0.3)))
cat(sprintf("Genes with w_32k > 0.5: %d\n", sum(gene_weights$w_32k > 0.5)))
cat(sprintf("Genes with w_32k > 1.0: %d\n", sum(gene_weights$w_32k > 1.0)))

cat("\nTop 20 by 32k weight:\n")
cat(sprintf("%-4s %-15s %8s %8s %6s\n", "Rank", "Gene", "w_32k", "w_128k", "dir"))
cat(strrep("-", 50), "\n")
top32 <- gene_weights %>% arrange(desc(w_32k)) %>% head(20)
for (i in 1:nrow(top32)) {
  r <- top32[i, ]
  dir_label <- ifelse(r$direction > 0, "up", "down")
  cat(sprintf("%-4d %-15s %8.3f %8.3f %6s\n", i, r$gene, r$w_32k, r$w_128k, dir_label))
}

cat("\nTop 20 by 128k weight:\n")
cat(sprintf("%-4s %-15s %8s %8s %6s\n", "Rank", "Gene", "w_128k", "w_32k", "dir"))
cat(strrep("-", 50), "\n")
top128 <- gene_weights %>% arrange(desc(w_128k)) %>% head(20)
for (i in 1:nrow(top128)) {
  r <- top128[i, ]
  dir_label <- ifelse(r$direction > 0, "up", "down")
  cat(sprintf("%-4d %-15s %8.3f %8.3f %6s\n", i, r$gene, r$w_128k, r$w_32k, dir_label))
}

# Is the 32k factor driven by outliers?
cat("\n== Distribution of 32k weights ==\n")
cat(sprintf("Quantiles: %s\n",
    paste(sprintf("%.3f", quantile(gene_weights$w_32k, c(0.5, 0.75, 0.9, 0.95, 0.99))),
          collapse = ", ")))
cat(sprintf("Quantiles of 128k weights: %s\n",
    paste(sprintf("%.3f", quantile(gene_weights$w_128k, c(0.5, 0.75, 0.9, 0.95, 0.99))),
          collapse = ", ")))
