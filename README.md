# Postoperative delirium screening schedules

Analysis code accompanying *Postoperative delirium detection under protocolised screening schedules: a hidden Markov modelling framework*.

The repository includes a fully synthetic example dataset. It illustrates the analytical workflow.

## Requirements

Python 3.13.5 (target), R 4.5.1, hmmTMB 1.1.2, data.table 1.18.0 and TMB 1.9.19. Install the R packages and their dependencies; a C++ toolchain may be required. The Python dependencies are listed in `requirements.txt`.

```sh
python -m venv .venv
# Activate the environment using the command appropriate to your shell.
python -m pip install -r requirements.txt
Rscript scripts/check_environment.R
python -m unittest discover -s tests -v
python src/analysis.py --quick
```

Run the full workflow (10 HMM starts per model, 2,000 paired patient bootstrap replicates, sensitivity analyses and masked-screen validation):

```sh
python src/analysis.py
```

If Rscript is not on PATH, supply `--rscript "path/to/Rscript"`. A Jupyter entry point is included in `Analysis.ipynb`.

## Analysis workflow

1. Select eligible POD cases and apply the screening coverage threshold in the synthetic example.
2. Construct postoperative time panels, preserving screening records and aggregating outcomes within intervals.
3. Fit two-state covariate-dependent HMMs using hmmTMB. Select the converged fit with the highest log-likelihood and align latent states by observed positivity.
4. Estimate interval-level screening positivity using binomial regression with patient-clustered standard errors and assess the circadian component.
5. Evaluate fixed, offset-averaged and random-uniform schedules analytically. Estimate conditional percentile intervals by paired patient-level bootstrap using SciPy.
6. Assess sensitivity to alternative model specifications and perform internal masked-screen validation using scikit-learn metrics.

## Results

The program prints the run directory under `outputs/`. Only aggregate results and the run manifest are retained after successful completion.

| File | Contents |
|---|---|
| `cohort.json` | Cohort and panel counts |
| `baseline.csv` | Descriptive statistics |
| `model_diagnostics.csv` | HMM and outcome-model diagnostics |
| `regression.csv` | Reference outcome-model coefficients |
| `circadian.csv` | Reference circadian component |
| `detection.csv` | Detection estimates for all fitted specifications |
| `incremental_gain.csv` | Reference-model gains |
| `sensitivity.csv` | Posterior comparisons (full run only) |
| `masked_validation.csv` | Internal validation metrics |
| `run_config.json` | Settings, versions and input/source hashes |

Generate the two result plots (PNG by default; `--format tif` for TIFF):

```sh
python scripts/plot_results.py outputs/<run-id>
```

The hidden `.cache/` directory contains intermediate files for resuming interrupted runs. It is removed after successful completion unless `--keep-cache` is supplied. Re-run the same command to resume.

## Data

See `docs/data_dictionary.md` for the prepared input schema. To regenerate the example, run `python scripts/generate_synthetic.py`.
