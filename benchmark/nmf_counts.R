#!/usr/bin/env Rscript
# Quick check: how many genes per NMF factor?
# Reuses unsupervised_nmf.R setup, just reports counts.

suppressMessages({library(DESeq2); library(tidyverse); library(NMF)})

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
col_data <- data.frame(construct=factor(lut_filt$construct),
                       dose=factor(lut_filt$MOI),
                       row.names=colnames(count_mat))
dds <- DESeqDataSetFromMatrix(count_mat, col_data, ~1)
dds <- estimateSizeFactors(dds)
nc <- counts(dds, normalized=TRUE)
keep <- rowSums(nc>=10)>=12; nc <- nc[keep,]

unique_mois <- sort(unique(lut_filt$MOI)); n_doses <- length(unique_mois)
idx_173 <- which(lut_filt$construct=="PRNP173")
idx_183 <- which(lut_filt$construct=="PRNP183")
lut_173 <- lut_filt[idx_173,]; lut_183 <- lut_filt[idx_183,]
base_173 <- pmax(rowMeans(nc[,idx_173[lut_173$MOI==0],drop=FALSE]),0.5)
base_183 <- pmax(rowMeans(nc[,idx_183[lut_183$MOI==0],drop=FALSE]),0.5)
fc_173 <- fc_183 <- matrix(0, nrow(nc), n_doses)
for(di in seq_along(unique_mois)) {
  d <- unique_mois[di]
  fc_173[,di] <- log2(pmax(rowMeans(nc[,idx_173[lut_173$MOI==d],drop=FALSE]),0.5)/base_173)
  fc_183[,di] <- log2(pmax(rowMeans(nc[,idx_183[lut_183$MOI==d],drop=FALSE]),0.5)/base_183)
}
use_doses <- 2:n_doses
nmf_mat <- cbind(pmax(fc_173[,use_doses],0), pmax(-fc_173[,use_doses],0),
                 pmax(fc_183[,use_doses],0), pmax(-fc_183[,use_doses],0))
rownames(nmf_mat) <- rownames(nc)
row_max <- apply(nmf_mat, 1, max)
nmf_mat <- nmf_mat[row_max > 0.1, ]

set.seed(42)
res <- nmf(nmf_mat, rank=4, method="brunet", nrun=10, seed=42)
W <- basis(res)

# Dominant factor per gene
dominant <- apply(W, 1, which.max)

cat("\nGenes per dominant factor:\n")
for(k in 1:4) {
  n <- sum(dominant==k)
  cat(sprintf("  Factor %d: %d genes (%.1f%%)\n", k, n, 100*n/length(dominant)))
}

# Factor 1 score thresholds
f1 <- W[,1]
cat(sprintf("\nFactor 1 score thresholds:\n"))
cat(sprintf("  >0.1: %d  >1: %d  >5: %d  >10: %d  >15: %d  >20: %d\n",
            sum(f1>0.1), sum(f1>1), sum(f1>5), sum(f1>10), sum(f1>15), sum(f1>20)))

# What do top Factor 1 genes look like?
cat("\nTop 10 Factor 1 genes:\n")
cat(sprintf("  %-15s %6s  173@128k  183@128k  diff\n", "Gene", "F1"))
f1_order <- order(f1, decreasing=TRUE)
for(i in 1:10) {
  idx <- f1_order[i]
  gid <- rownames(W)[idx]
  gi <- which(rownames(nc) == gid)
  gname <- ifelse(is.na(gene_display[gid]), gid, gene_display[gid])
  cat(sprintf("  %-15s %6.1f  %7.2f   %7.2f   %6.2f\n",
              gname, f1[idx],
              fc_173[gi, n_doses], fc_183[gi, n_doses],
              fc_173[gi, n_doses] - fc_183[gi, n_doses]))
}

# Are F1 genes going UP in 173 but NOT in 183?
cat("\nFactor 1 dominant genes: mean FC at 128k\n")
f1_dominant <- which(dominant == 1)
gi_f1 <- match(rownames(W)[f1_dominant], rownames(nc))
cat(sprintf("  Mean 173@128k: %.3f\n", mean(fc_173[gi_f1, n_doses])))
cat(sprintf("  Mean 183@128k: %.3f\n", mean(fc_183[gi_f1, n_doses])))
cat(sprintf("  Mean diff:     %.3f\n", mean(fc_173[gi_f1, n_doses] - fc_183[gi_f1, n_doses])))
