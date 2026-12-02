cat(R.version.string, "\n")
for (p in c("hmmTMB", "data.table", "TMB")) {
  if (!requireNamespace(p, quietly = TRUE)) stop(paste("Missing package:", p))
  cat(p, as.character(packageVersion(p)), "\n")
}
