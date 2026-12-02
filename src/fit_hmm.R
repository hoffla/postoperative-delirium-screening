suppressPackageStartupMessages({
  library(hmmTMB)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) {
  stop("Usage: <in_csv> <out_csv> <config> <sticky> <start_id>")
}

in_csv   <- args[[1]]
out_csv  <- args[[2]]
config   <- ifelse(length(args) >= 3, args[[3]], "A_full")
sticky   <- ifelse(length(args) >= 4, as.numeric(args[[4]]), 0.95)
start_id <- as.integer(args[[5]])
n_starts <- 1L

message("Input:  ", in_csv)
message("Output: ", out_csv)
message("Config: ", config)
message("Sticky: ", sticky, "  n_starts: ", n_starts)

if (!is.finite(sticky) || sticky <= 0 || sticky >= 1 || is.na(n_starts) || n_starts < 1L) {
  stop("Invalid sticky transition probability or number of starts")
}
if (!grepl("\\.csv$", out_csv)) stop("Output must end in .csv")
dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
dt <- fread(in_csv, colClasses = list(character = "patient_id"))

req_base <- c("patient_id", "bin_index", "Y_obs", "pod_day", "bin_start_hours", "sin1", "cos1")

emit_formula <- NULL
trans_formula <- NULL
req_extra <- character(0)

if (config == "A_full") {
  emit_formula <- ~ pod_day + bin_start_hours + last_Y + last_Y_missing +
    time_since_last_meas_h + time_since_last_meas_h_missing +
    n_meas_prev_6h + n_meas_prev_12h + n_meas_prev_24h + sin1 + cos1

  trans_formula <- ~ pod_day + sin1 + cos1
  req_extra <- c(
    "last_Y", "last_Y_missing",
    "time_since_last_meas_h", "time_since_last_meas_h_missing",
    "n_meas_prev_6h", "n_meas_prev_12h", "n_meas_prev_24h"
  )

} else if (config == "B_nohistory") {
  emit_formula <- ~ pod_day + bin_start_hours + sin1 + cos1
  trans_formula <- ~ pod_day + sin1 + cos1

} else if (config == "C_simpleTrans") {
  emit_formula <- ~ pod_day + bin_start_hours + last_Y + last_Y_missing +
    time_since_last_meas_h + time_since_last_meas_h_missing +
    n_meas_prev_6h + n_meas_prev_12h + n_meas_prev_24h + sin1 + cos1

  trans_formula <- ~ pod_day
  req_extra <- c(
    "last_Y", "last_Y_missing",
    "time_since_last_meas_h", "time_since_last_meas_h_missing",
    "n_meas_prev_6h", "n_meas_prev_12h", "n_meas_prev_24h"
  )

} else {
  stop(paste("Unknown config:", config))
}

req <- unique(c(req_base, req_extra))
miss <- setdiff(req, names(dt))
if (length(miss) > 0) stop(paste("Missing required columns:", paste(miss, collapse = ", ")))

dt[, patient_id := as.character(patient_id)]
dt[, ID := factor(patient_id)]

setorder(dt, ID, bin_index)

if (anyDuplicated(dt[, .(ID, bin_index)]) > 0) {
  stop("Duplicated rows found for the same ID and bin_index. Please deduplicate the panel before HMM fitting.")
}

for (nm in req) {
  if (nm != "patient_id") dt[[nm]] <- as.numeric(dt[[nm]])
}

covariate_cols <- setdiff(req, c("patient_id", "Y_obs"))
na_covariates <- covariate_cols[vapply(covariate_cols, function(nm) any(is.na(dt[[nm]])), logical(1))]
if (length(na_covariates) > 0) {
  stop(paste("Missing values in HMM covariates:", paste(na_covariates, collapse = ", ")))
}

message("Independent time series column created: ID = factor(patient_id)")
message("Number of patients / independent series: ", length(unique(dt$ID)))

message("Emission formula: ", deparse(emit_formula))
message("Transition formula: ", deparse(trans_formula))

fit_one <- function(seed) {
  set.seed(seed)

  n_states <- 2L

  tpm0 <- matrix(
    c(sticky, 1 - sticky,
      1 - sticky, sticky),
    nrow = 2,
    byrow = TRUE
  )

  hid <- MarkovChain$new(
    data = dt,
    formula = trans_formula,
    n_states = n_states,
    tpm = tpm0,
    initial_state = "shared"
  )

  prob_init <- pmin(pmax(runif(n_states, min = 0.05, max = 0.95), 1e-4), 1 - 1e-4)

  obs_par0 <- list(
    Y_obs = list(
      prob = prob_init,
      size = rep(1, n_states)
    )
  )

  obs_forms <- list(
    Y_obs = list(
      prob = emit_formula
    )
  )

  obs <- Observation$new(
    data = dt,
    dists = list(Y_obs = "binom"),
    formulas = obs_forms,
    n_states = n_states,
    par = obs_par0
  )

  hmm <- HMM$new(hid = hid, obs = obs)

  tryCatch({
    hmm$fit(silent = FALSE, control = list(eval.max = 4000, iter.max = 4000, trace = if (Sys.getenv("POD_TRACE") == "1") 1 else 0))
    ll <- -hmm$out()$objective
    if (length(ll) != 1L || !is.finite(ll)) stop("Non-finite log likelihood")
    opt <- hmm$out()
    converged <- isTRUE(opt$convergence == 0L)
    if (identical(Sys.getenv("POD_REQUIRE_CONVERGENCE"), "1") && !converged) {
      return(list(ok = FALSE, ll = ll, hmm = NULL, convergence = opt$convergence, msg = as.character(opt$message)))
    }
    list(ok = TRUE, ll = ll, hmm = hmm, convergence = opt$convergence, msg = as.character(opt$message))
  }, error = function(e) {
    list(ok = FALSE, ll = NA_real_, hmm = NULL, msg = conditionMessage(e))
  })
}


result <- tryCatch(fit_one(1000L + start_id), error = function(e) list(ok = FALSE, ll = NA_real_, msg = conditionMessage(e)))
if (isTRUE(result$ok)) {
  sp <- result$hmm$state_probs()
  vit <- result$hmm$viterbi()
  if (nrow(sp) != nrow(dt) || length(vit) != nrow(dt) || any(!is.finite(sp)) || max(abs(rowSums(sp)-1)) > 1e-6) stop("Invalid posterior")
  fwrite(data.table(patient_id = dt$patient_id, bin_index = dt$bin_index,
                    p_state1 = sp[, 1], p_state2 = sp[, 2], state_viterbi = as.integer(vit)), out_csv)
  tryCatch(capture.output(result$hmm$coeff_fe(), file = sub("\\.csv$", "_coefficients.txt", out_csv)), error = function(e) message(conditionMessage(e)))
}
fwrite(data.table(start = start_id, ok = isTRUE(result$ok), logLik = result$ll,
                  convergence = if (is.null(result$convergence)) NA_integer_ else result$convergence,
                  message = if (is.null(result$msg)) "" else result$msg),
       sub("\\.csv$", "_summary.csv", out_csv))
