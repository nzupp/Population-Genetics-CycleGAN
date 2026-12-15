library(abc)
library(transport)
library(arrow)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("usage: Rscript Rabc.R <CEU|YRI|CHB> [drop]")
target <- args[1]
drop_flag <- length(args) >= 2 && args[2] == "drop"
fs <- if (drop_flag) "noTDcorr" else "all"

ABC_TOL <- 0.01
csv_dir <- "/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/validation/abc/abc_csvs"
out_dir <- "/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/validation/abc"

populations <- c("CEU", "YRI", "CHB")
sizes <- c(5, 10, 15, 20)
reps <- 1:10
stat_cols <- c("pi", "tajima_d", "maf", "seg_sites", "h_mean", "h_std")

if (!target %in% populations) stop("target must be one of: ", paste(populations, collapse = ", "))

time_param <- if (target == "YRI") "T_B" else "T_EU_AS"

pairs <- combn(stat_cols, 2)
marg_features <- as.vector(outer(c("_mean", "_q25", "_q50", "_q75"), stat_cols, function(k, s) paste0(s, k)))
corr_features <- paste0("corr_", pairs[1, ], "__", pairs[2, ])
if (drop_flag) corr_features <- setdiff(corr_features, "corr_tajima_d__h_mean")
features <- c(marg_features, corr_features)

load_sims <- function(path) {
  tbl <- read_parquet(path, col_select = c("sim_id", paste0("sim_", features), time_param, "N0"))
  sumstat <- as.matrix(tbl[, paste0("sim_", features)])
  keep <- apply(sumstat, 2, function(x) mad(x) > 0)
  list(sumstat = sumstat[, keep, drop = FALSE], keep = keep, params = as.matrix(tbl[, c(time_param, "N0")]), ids = tbl$sim_id)
}

load_obs <- function(path) {
  tbl <- read_parquet(path, col_select = paste0("obs_", features))
  unlist(tbl[1, ])
}

run_abc <- function(sims, obs) {
  res <- abc(target = obs[sims$keep], param = sims$params, sumstat = sims$sumstat, tol = ABC_TOL, method = "rejection")
  list(post = res$unadj.values, ids = sims$ids[res$region])
}

compare <- function(res, type, reference, n, rep) {
  data.frame(target = target, type = type, reference = reference, n = n, replicate = rep,
             wd_T = wasserstein1d(full$post[, 1], res$post[, 1]),
             wd_N0 = wasserstein1d(full$post[, 2], res$post[, 2]),
             bias_T = median(res$post[, 1]) / median(full$post[, 1]) - 1,
             bias_N0 = median(res$post[, 2]) / median(full$post[, 2]) - 1,
             overlap = length(intersect(res$ids, full$ids)) / length(res$ids))
}

full_path <- file.path(csv_dir, paste0(target, "_full_v_sims.parquet"))
full_sims <- load_sims(full_path)
full <- run_abc(full_sims, load_obs(full_path))

rows <- list()
for (size in sizes) {
  sub_sims <- NULL
  for (rep in reps) {
    sub_path <- file.path(csv_dir, paste0(target, "_n", size, "_rep", rep, "_subsample_v_sims.parquet"))
    if (is.null(sub_sims)) sub_sims <- load_sims(sub_path)
    rows[[length(rows) + 1]] <- compare(run_abc(sub_sims, load_obs(sub_path)), "subsample", target, size, rep)

    for (reference in populations) {
      tf_path <- file.path(csv_dir, paste0(target, "_from_", reference, "_n", size, "_rep", rep, "_transform_v_sims.parquet"))
      if (!file.exists(tf_path)) next
      rows[[length(rows) + 1]] <- compare(run_abc(full_sims, load_obs(tf_path)), "transform", reference, size, rep)
    }
  }
}

res <- do.call(rbind, rows)
write.csv(res, file.path(out_dir, paste0("abc_", target, "_", fs, ".csv")), row.names = FALSE)

cols <- c("wd_T", "wd_N0", "bias_T", "bias_N0", "overlap")
mean_sd <- function(x) sprintf("%.3f (%.3f)", mean(x), sd(x))
summary_tbl <- aggregate(res[, cols], by = res[, c("n", "type", "reference")], FUN = mean_sd)
summary_tbl <- summary_tbl[order(summary_tbl$n, summary_tbl$type, summary_tbl$reference), ]
cat(target, fs, "| full medians: T =", round(median(full$post[, 1]), 1), " N0 =", round(median(full$post[, 2]), 1), "\n")
print(summary_tbl, row.names = FALSE)