import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import pickle
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import bootstrap
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from tqdm.auto import tqdm

from comparison import compare_posteriors
from config import (
    ANCHOR_TOLERANCE_SECONDS,
    BASELINE,
    BOOT_BATCH,
    CSV_SEP,
    EXCLUDE_DEMENTIA,
    HORIZON,
    IMPLEMENTATIONS,
    MODEL_SPECS,
    N_BOOT,
    N_STARTS,
    SCHEDULES,
    SEED,
    THRESHOLD,
    TIMEZONE,
    TRACE_OPTIMIZER,
)
from descriptive import descriptive_tables
from outcome import (
    analyse_circadian_component,
    attach_posterior,
    coefficient_table,
    fit_outcome,
)
from panel import build_panel, panel_diagnostics
from schedules import probabilities_for_patient, summarize_bootstrap
from validation import make_masked_panel

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_checkpoint(path, obj):
    atomic_bytes(path, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def load_checkpoint(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def write_csv(frame, path):
    atomic_bytes(path, frame.to_csv(index=False, sep=CSV_SEP).encode("utf-8"))


def write_json(path, obj):
    atomic_bytes(path, json.dumps(obj, indent=2, default=str).encode("utf-8"))


def pause_check():
    if (RUN_DIR / "PAUSE").exists():
        raise KeyboardInterrupt("PAUSE requested; completed checkpoints are safe.")


EVENT_COLUMNS = [
    "patient_id",
    "eval_time",
    "hours_since_surgery",
    "Y",
    "age",
    "sex",
    "frailty_status",
    "surgery_type",
    "surgery_duration_min",
    "los",
    "los_h",
]


def require_columns(frame, columns):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def read_table(path, id_col="Pseudonym"):
    path = Path(path)

    if path.suffix.lower() == ".sav":
        frame = pd.read_spss(path)
    elif path.suffix.lower() == ".xlsx":
        frame = pd.read_excel(path, dtype={id_col: str})
    else:
        frame = pd.read_csv(path, dtype={id_col: str}, sep=None, engine="python")

    frame.columns = frame.columns.str.strip()
    require_columns(frame, [id_col])
    frame[id_col] = frame[id_col].astype("string").str.strip()

    if frame[id_col].isna().any() or frame[id_col].eq("").any():
        raise ValueError(f"Missing patient identifier in {path.name}")

    return frame


def unique_patients(frame):
    if frame["Pseudonym"].duplicated().any():
        raise ValueError("Multiple patient records in clinical dataset")
    return frame


def numeric(series):
    return pd.to_numeric(
        series.astype("string").str.replace(",", ".", regex=False), errors="coerce"
    ).astype(float)


def local_timestamp(values):
    parsed = pd.to_datetime(values, errors="raise")

    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert(TIMEZONE)

    return parsed.dt.tz_localize(TIMEZONE, ambiguous="raise", nonexistent="raise")


def resolve_surgical_anchor(d, audit):
    elapsed = pd.to_timedelta(d["hours_since_surgery"], unit="h")
    local_time = d["eval_time"].dt.tz_localize(None)
    inferred = local_time - elapsed
    anchor = inferred.groupby(d["patient_id"]).transform("median")
    deviation = (inferred - anchor).abs().dt.total_seconds()

    audit["max_anchor_deviation_seconds"] = float(deviation.max())

    invalid = deviation.gt(ANCHOR_TOLERANCE_SECONDS)
    audit["inconsistent_anchor_patients"] = int(d.loc[invalid, "patient_id"].nunique())

    if invalid.any():
        diagnostics = d.loc[invalid, ["patient_id", "eval_time", "hours_since_surgery"]].copy()
        diagnostics["inferred_anchor"] = inferred.loc[invalid]
        diagnostics["deviation_seconds"] = deviation.loc[invalid]
        diagnostics.to_csv(PRIVATE / "surgical_anchor_diagnostics.csv", index=False)
        raise ValueError("Inconsistent surgical anchors")

    return anchor.dt.tz_localize(TIMEZONE, ambiguous="raise", nonexistent="raise")


def prepare_events(raw, patients):
    require_columns(raw, EVENT_COLUMNS)
    require_columns(patients, ["Pseudonym", "OutcomeQV_DSM5", "isDementia"])

    cases = patients.loc[patients["OutcomeQV_DSM5"].eq("Delirium")].copy()
    no_dementia = cases["isDementia"].eq("No")
    eligible = cases.loc[no_dementia].copy() if EXCLUDE_DEMENTIA else cases.copy()

    d = raw.loc[raw["patient_id"].isin(eligible["Pseudonym"]), EVENT_COLUMNS].copy()

    audit = {
        "source_event_rows": len(raw),
        "source_patients": int(raw["patient_id"].nunique()),
        "confirmed_POD": len(cases),
        "confirmed_without_documented_dementia": int(no_dementia.sum()),
        "confirmed_with_documented_dementia": int(cases["isDementia"].eq("Yes").sum()),
        "confirmed_unknown_dementia_status": int((~cases["isDementia"].isin(["Yes", "No"])).sum()),
        "eligible_after_dementia_rule": len(eligible),
        "eligible_patients_in_events": int(d["patient_id"].nunique()),
        "raw_eligible_event_rows": len(d),
        "duplicate_event_rows_removed": 0,
    }

    if d.empty:
        raise ValueError("No eligible patients found in the final dataset")

    for col in ["hours_since_surgery", "Y", "age", "surgery_duration_min", "los", "los_h"]:
        d[col] = numeric(d[col])

    d["eval_time"] = local_timestamp(d["eval_time"])

    invalid = (
        d["eval_time"].isna()
        | ~np.isfinite(d["hours_since_surgery"])
        | ~d["Y"].isin([0, 1])
        | ~np.isfinite(d["los_h"])
        | d["los_h"].le(0)
    )

    if invalid.any():
        diagnostics = d.loc[
            invalid, ["patient_id", "eval_time", "hours_since_surgery", "Y", "los_h"]
        ]
        diagnostics.to_csv(PRIVATE / "invalid_screening_data.csv", index=False)
        raise ValueError("Invalid screening data: review the diagnostic table")

    los_range = d.groupby("patient_id")["los_h"].agg(["min", "max"])
    inconsistent_los = los_range["max"].sub(los_range["min"]).gt(1e-6)

    if inconsistent_los.any():
        raise ValueError("Inconsistent LOS within patient")

    if d.groupby("patient_id")[BASELINE].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Inconsistent baseline model covariates within patient")

    d["Y"] = d["Y"].astype(int)
    d["los"] = d["los_h"] / 24

    d["surgery_end"] = resolve_surgical_anchor(d, audit)
    d["hours_since_surgery_original"] = d["hours_since_surgery"]
    d["hours_since_surgery"] = (d["eval_time"] - d["surgery_end"]).dt.total_seconds() / 3600

    correction = d["hours_since_surgery"] - d["hours_since_surgery_original"]

    audit["screenings_with_time_correction_over_60s"] = int(correction.abs().gt(1 / 60).sum())
    audit["max_postoperative_time_correction_hours"] = float(correction.abs().max())

    d["t_max_h"] = d["los_h"].clip(upper=HORIZON)

    before_surgery = d["hours_since_surgery"].lt(0)
    after_discharge = d["hours_since_surgery"].ge(d["los_h"])
    after_horizon = d["hours_since_surgery"].ge(HORIZON)
    in_window = ~before_surgery & ~after_discharge & ~after_horizon

    audit.update(
        {
            "events_before_surgery_end": int(before_surgery.sum()),
            "events_at_or_after_discharge": int(after_discharge.sum()),
            "events_at_or_after_horizon": int(after_horizon.sum()),
            "events_outside_window": int((~in_window).sum()),
            "screenings_within_followup": int(in_window.sum()),
        }
    )

    return d, d.loc[in_window].copy(), audit, eligible


def select_cohort(all_events, events, eligible, audit):
    p = all_events.groupby("patient_id", as_index=False).agg(
        los_h=("los_h", "first"), t_max_h=("t_max_h", "first")
    )

    p["n_days"] = np.ceil(p["t_max_h"] / 24).astype(int)

    observed = events.assign(pod_day=(events["hours_since_surgery"] // 24).astype(int))
    counts = observed.groupby(["patient_id", "pod_day"]).size().rename("n_screenings")

    days = p.merge(pd.DataFrame({"pod_day": range(int(np.ceil(HORIZON / 24)))}), how="cross")
    days = days.loc[days["pod_day"].lt(days["n_days"])].copy()
    days = days.merge(counts, on=["patient_id", "pod_day"], how="left", validate="one_to_one")

    days["n_screenings"] = days["n_screenings"].fillna(0).astype(int)
    days["day_score"] = (days["n_screenings"] / 2).clip(upper=1)

    compliance = days.groupby("patient_id", as_index=False).agg(
        n_days=("pod_day", "size"),
        total_score=("day_score", "sum"),
        mean_day_score=("day_score", "mean"),
        n_screenings=("n_screenings", "sum"),
    )

    compliance["meets_80pct"] = compliance["mean_day_score"].ge(THRESHOLD)
    compliance["included"] = compliance["meets_80pct"] & compliance["n_screenings"].gt(0)

    ids = compliance.loc[compliance["included"], "patient_id"]
    selected = events.loc[events["patient_id"].isin(ids)].copy()

    if compliance["n_screenings"].sum() != len(events):
        raise ValueError("Screening count mismatch")

    audit.update(
        {
            "eligible_with_valid_timestamps": len(p),
            "eligible_without_event_data": len(eligible) - len(p),
            "eligible_with_in_window_screen": int(events["patient_id"].nunique()),
            "patients_below_compliance_threshold": int((~compliance["meets_80pct"]).sum()),
            "patients_without_in_window_screening": int(compliance["n_screenings"].eq(0).sum()),
            "patients_excluded_by_compliance": int((~compliance["included"]).sum()),
            "analytic_cohort": len(ids),
            "analytic_screenings": len(selected),
        }
    )

    if selected.empty:
        raise ValueError("No patients meet screening coverage")

    return selected, compliance, days, audit


def prepare_cohort():
    patients = unique_patients(read_table(PATIENTS_FILE))
    raw = read_table(EVENTS_FILE, id_col="patient_id")

    all_events, events, audit, eligible = prepare_events(raw, patients)
    selected, _, _, audit = select_cohort(all_events, events, eligible, audit)

    corrected_los = all_events.groupby("patient_id")["los"].first()

    if "los" in patients.columns:
        patients["los_original"] = patients["los"]

    patients["los"] = patients["Pseudonym"].map(corrected_los)

    print(f"Source patients: {audit['source_patients']}")
    print(f"Source screenings: {audit['source_event_rows']}")
    print(f"Confirmed POD: {audit['confirmed_POD']}")
    print(f"POD without dementia: {audit['confirmed_without_documented_dementia']}")
    print(f"Eligible patients in dataset: {audit['eligible_patients_in_events']}")
    print(f"Patients below compliance threshold: {audit['patients_below_compliance_threshold']}")
    print(f"Analytic cohort: {audit['analytic_cohort']}")
    print(f"Analytic screenings: {audit['analytic_screenings']}")
    print("Screenings removed by deduplication: 0")

    return selected, audit, patients


def run_r_start(panel_path, folder, config, sticky, start_id):
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f"start_{start_id:03d}.pkl"
    if checkpoint.exists():
        return load_checkpoint(checkpoint)
    pause_check()
    posterior_path = folder / f"start_{start_id:03d}.csv"
    summary_path = posterior_path.with_name(posterior_path.stem + "_summary.csv")
    log_path = posterior_path.with_suffix(".log")
    for p in [posterior_path, summary_path]:
        p.unlink(missing_ok=True)
    env = {
        **os.environ,
        "POD_REQUIRE_CONVERGENCE": "1",
        "POD_TRACE": "1" if TRACE_OPTIMIZER else "0",
    }
    command = [
        str(RSCRIPT),
        str(ROOT / "src" / "fit_hmm.R"),
        str(panel_path),
        str(posterior_path),
        config,
        str(sticky),
        str(start_id),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            with tqdm(total=None, desc=f"R start {start_id}", unit="s", leave=False) as progress:
                while proc.poll() is None:
                    time.sleep(1)
                    progress.update(1)
                    if progress.n % 5 == 0:
                        with log_path.open("rb") as reader:
                            reader.seek(max(0, log_path.stat().st_size - 2048))
                            lines = reader.read().decode(errors="replace").splitlines()
                        if lines:
                            progress.set_postfix_str(lines[-1][:90], refresh=True)
                if proc.returncode:
                    raise RuntimeError(f"R exited with code {proc.returncode}; inspect {log_path}")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
    summary = pd.read_csv(summary_path).iloc[0].to_dict()
    ok = str(summary["ok"]).lower() in ("true", "1")
    summary["ok"] = ok
    post = pd.read_csv(posterior_path, dtype={"patient_id": str}) if ok else None
    result = (summary, post)
    save_checkpoint(checkpoint, result)
    return result


def fit_hmm(panel, folder, config, sticky):
    folder.mkdir(parents=True, exist_ok=True)
    best_path = folder / "best_hmm.pkl"
    if best_path.exists():
        print(f"[resume] {folder.name}: HMM complete")
        return load_checkpoint(best_path)
    panel_path = folder / "panel_for_R.csv"
    columns = [
        "patient_id",
        "ID",
        "bin_index",
        "Y_obs",
        "pod_day",
        "bin_start_hours",
        "sin1",
        "cos1",
        "last_Y",
        "last_Y_missing",
        "time_since_last_meas_h",
        "time_since_last_meas_h_missing",
        "n_meas_prev_6h",
        "n_meas_prev_12h",
        "n_meas_prev_24h",
    ]
    write_csv(panel[columns], panel_path)
    records, best = [], None
    with tqdm(range(1, N_STARTS + 1), desc=f"HMM {folder.name}", unit="start") as progress:
        for start in progress:
            pause_check()
            summary, post = run_r_start(panel_path, folder / "starts", config, sticky, start)
            records.append(summary)
            write_csv(pd.DataFrame(records), folder / "hmm_starts.csv")
            if (
                summary["ok"]
                and int(summary["convergence"]) == 0
                and np.isfinite(summary["logLik"])
            ):
                if best is None or summary["logLik"] > best[0]["logLik"]:
                    best = (summary, post)
            progress.set_postfix(
                converged=sum(bool(r["ok"]) for r in records),
                best_ll=f"{best[0]['logLik']:.2f}" if best else "NA",
            )
    if best is None:
        raise RuntimeError(f"No converged fit for {folder.name}; inspect hmm_starts.csv and logs")
    best[0].update(
        n_starts=len(records),
        n_converged=sum(bool(r["ok"]) and int(r["convergence"]) == 0 for r in records),
    )
    save_checkpoint(best_path, best)
    return best


def patient_probability_matrix(panel, bin_hours):
    groups = panel.groupby("patient_id", sort=True)
    rows = []
    for _, group in tqdm(groups, desc="Patient schedule probabilities", unit="patient"):
        pause_check()
        rows.append(probabilities_for_patient(group, bin_hours))
    return np.stack(rows)


def bootstrap_schedules(matrix, folder):
    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] < 2:
        raise ValueError("Invalid patient probability matrix")

    if matrix.shape[1] != len(SCHEDULES) * len(IMPLEMENTATIONS):
        raise ValueError("Unexpected number of screening schedules")

    if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError("Invalid detection probabilities")

    def statistic(*samples, axis=-1):
        return np.stack([np.mean(sample, axis=axis) for sample in samples], axis=0)

    data = tuple(matrix.T)
    chunks = []

    fingerprint = hashlib.sha256(
        matrix.tobytes() + str((matrix.shape, SEED, N_BOOT, BOOT_BATCH, scipy.__version__)).encode()
    ).hexdigest()[:16]

    checkpoint_dir = folder / "bootstrap_scipy_batches" / fingerprint

    with tqdm(total=N_BOOT, desc="Paired patient bootstrap", unit="rep") as progress:
        for begin in range(0, N_BOOT, BOOT_BATCH):
            pause_check()

            end = min(begin + BOOT_BATCH, N_BOOT)
            path = checkpoint_dir / f"{begin:06d}.pkl"

            if path.exists():
                chunk = load_checkpoint(path)
            else:
                result = bootstrap(
                    data,
                    statistic,
                    paired=True,
                    vectorized=True,
                    n_resamples=end - begin,
                    batch=end - begin,
                    confidence_level=0.95,
                    method="percentile",
                    rng=np.random.default_rng(np.random.SeedSequence([SEED, begin])),
                )

                chunk = result.bootstrap_distribution.T
                save_checkpoint(path, chunk)

            if chunk.shape != (end - begin, matrix.shape[1]):
                raise ValueError("Invalid bootstrap checkpoint dimensions")

            chunks.append(chunk)
            progress.update(len(chunk))

    return summarize_bootstrap(matrix, np.concatenate(chunks, axis=0))


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_environment(args):
    global RUN_DIR, PRIVATE, RSCRIPT, EVENTS_FILE, PATIENTS_FILE, N_STARTS, N_BOOT

    EVENTS_FILE = args.events.resolve()
    PATIENTS_FILE = args.patients.resolve()
    N_STARTS, N_BOOT = (2, 100) if args.quick else (10, 2000)
    RSCRIPT = args.rscript or shutil.which("Rscript")

    if not RSCRIPT:
        raise RuntimeError(
            "Rscript not found. Install R and the required packages, or use --rscript."
        )
    check = ROOT / "scripts" / "check_environment.R"
    r = subprocess.run([RSCRIPT, str(check)], capture_output=True, text=True, errors="replace")

    if r.returncode:
        raise RuntimeError(r.stdout + "\n" + r.stderr)

    packages = (
        "numpy",
        "pandas",
        "statsmodels",
        "scipy",
        "scikit-learn",
        "tqdm",
        "tzdata",
        "openpyxl",
        "pyreadstat",
        "matplotlib",
    )

    settings = {
        "inputs": {"events": file_hash(EVENTS_FILE), "patients": file_hash(PATIENTS_FILE)},
        "python": platform.python_version(),
        "packages": {name: package_version(name) for name in packages},
        "r": r.stdout.strip(),
        "source": {p.name: file_hash(p) for p in sorted((ROOT / "src").glob("*")) if p.is_file()},
        "horizon": HORIZON,
        "threshold": THRESHOLD,
        "timezone": TIMEZONE,
        "n_starts": N_STARTS,
        "n_boot": N_BOOT,
        "seed": SEED,
        "models": MODEL_SPECS,
        "schedules": SCHEDULES,
    }
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    RUN_DIR = args.output.resolve() / key
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE = RUN_DIR / ".cache"
    PRIVATE.mkdir(exist_ok=True)
    write_json(RUN_DIR / "run_config.json", settings)
    print(f"Run directory: {RUN_DIR}", flush=True)


def analyse_model(name, panel, bin_hours, config, sticky, circadian=False):
    folder = PRIVATE / name
    folder.mkdir(exist_ok=True)
    summary, posterior = fit_hmm(panel, folder, config, sticky)
    attached, checks = attach_posterior(panel, posterior)
    predicted, outcome, levels = fit_outcome(attached)
    diagnostics = {
        "model": name,
        **summary,
        **checks,
        "glm_nobs": outcome.nobs,
        "glm_logLik": outcome.llf,
        "glm_deviance": outcome.deviance,
        "glm_aic": outcome.aic,
        "glm_null_deviance": outcome.null_deviance,
        "glm_converged": outcome.converged,
        "cox_snell_r2": outcome.pseudo_rsquared(kind="cs"),
    }
    if circadian:
        write_csv(coefficient_table(outcome), RUN_DIR / "regression.csv")
        circ, _, _ = analyse_circadian_component(attached, outcome, levels=levels)
        write_csv(circ, RUN_DIR / "circadian.csv")
    matrix = patient_probability_matrix(predicted, bin_hours)
    detection, _, gain = bootstrap_schedules(matrix, folder)
    return attached, detection, gain, diagnostics


def masked_validation(panel):
    folder = PRIVATE / "masked_validation"
    folder.mkdir(exist_ok=True)

    masked, held = make_masked_panel(panel)
    _, posterior = fit_hmm(masked, folder, "A_full", 0.95)
    attached, _ = attach_posterior(masked, posterior)
    predicted, _, _ = fit_outcome(attached)

    scored = held.merge(
        predicted[["patient_id", "bin_index", "pY"]],
        on=["patient_id", "bin_index"],
        how="left",
        validate="one_to_one",
    )

    y = scored["held_Y"].to_numpy(dtype=float)
    p = scored["pY"].to_numpy(dtype=float)

    if len(y) == 0:
        raise ValueError("No masked screening intervals available")

    if not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid outcomes or predicted probabilities")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Predicted probabilities outside [0, 1]")

    metrics = pd.DataFrame(
        [
            {
                "n_held_out": len(y),
                "positive_fraction": y.mean(),
                "mean_predicted_probability": p.mean(),
                "brier_score": brier_score_loss(y, p),
                "log_loss": log_loss(y, p, labels=[0, 1]),
                "AUROC": roc_auc_score(y, p) if np.unique(y).size == 2 else np.nan,
            }
        ]
    )

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Postoperative delirium screening schedule analysis"
    )
    parser.add_argument("--events", type=Path, default=ROOT / "data" / "synthetic_screenings.csv")
    parser.add_argument("--patients", type=Path, default=ROOT / "data" / "synthetic_patients.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--rscript")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Two starts and 100 bootstrap replicates; demonstration only",
    )
    parser.add_argument(
        "--keep-cache", action="store_true", help="Keep intermediate files after a successful run"
    )
    args = parser.parse_args()
    run_environment(args)
    selected, audit, patients = prepare_cohort()
    ids = selected.patient_id.unique()
    continuous, categorical = descriptive_tables(patients.loc[patients.Pseudonym.isin(ids)])
    continuous = continuous.rename(columns={"N_valid": "n_valid", "N_missing": "n_missing"})
    categorical = categorical.rename(columns={"n (%)": "Summary"})
    columns = ["Variable", "Level", "statistic", "Summary", "n_valid", "n_missing"]
    baseline = pd.concat([continuous, categorical.assign(statistic="n (%)")], ignore_index=True)
    write_csv(baseline.reindex(columns=columns), RUN_DIR / "baseline.csv")
    panel_hours = (2,) if args.quick else (1, 2)
    panels = {h: build_panel(selected, h) for h in panel_hours}
    write_json(
        RUN_DIR / "cohort.json",
        {"cohort": audit, "panels": {h: panel_diagnostics(p) for h, p in panels.items()}},
    )
    reference, detection, gain, diagnostics = analyse_model(
        "A_full", panels[2], *MODEL_SPECS["A_full"], circadian=True
    )
    comparisons, schedules, model_checks = [], [detection.assign(model="A_full")], [diagnostics]
    write_csv(gain, RUN_DIR / "incremental_gain.csv")
    if not args.quick:
        for name, spec in list(MODEL_SPECS.items())[1:]:
            alternative, detection, _, diagnostics = analyse_model(name, panels[spec[0]], *spec)
            comparisons.extend(
                dict(model=name, **r) for r in compare_posteriors(reference, alternative, spec[0])
            )
            schedules.append(detection.assign(model=name))
            model_checks.append(diagnostics)
        long_events = selected.loc[selected.los_h.ge(HORIZON)]
        if not long_events.empty:
            long_panel = build_panel(long_events, 2)
            _, detection, _, diagnostics = analyse_model(
                "LOS120_A_full", long_panel, *MODEL_SPECS["A_full"]
            )
            schedules.append(detection.assign(model="LOS120_A_full"))
            model_checks.append(diagnostics)
        write_csv(pd.DataFrame(comparisons), RUN_DIR / "sensitivity.csv")
    write_csv(pd.concat(schedules, ignore_index=True), RUN_DIR / "detection.csv")
    write_csv(pd.DataFrame(model_checks), RUN_DIR / "model_diagnostics.csv")
    write_csv(masked_validation(panels[2]), RUN_DIR / "masked_validation.csv")
    if not args.keep_cache:
        shutil.rmtree(PRIVATE)
    print(f"Completed: {RUN_DIR}", flush=True)


if __name__ == "__main__":
    main()
