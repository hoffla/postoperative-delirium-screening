import numpy as np
import pandas as pd
import statsmodels.api as sm


def attach_posterior(panel, posterior):
    keys = ["patient_id", "bin_index"]
    p = panel.merge(posterior, on=keys, validate="one_to_one", how="outer", indicator=True)
    if not p["_merge"].eq("both").all():
        raise ValueError("Panel and posterior keys do not match")
    p = p.drop(columns="_merge")
    states = p[["p_state1", "p_state2"]].to_numpy()
    if (
        not np.isfinite(states).all()
        or (states < -1e-8).any()
        or (states > 1 + 1e-8).any()
        or not np.allclose(states.sum(axis=1), 1, atol=1e-6)
    ):
        raise ValueError("Invalid posterior state probabilities")
    m = p.loc[p["O_bin"].eq(1)]
    if m.empty or any(m[c].sum() <= 1e-10 for c in ["p_state1", "p_state2"]):
        raise ValueError("Degenerate state weights or no observed intervals")
    rates = [np.average(m["Y_bin"], weights=m[c]) for c in ["p_state1", "p_state2"]]
    state = int(np.argmax(rates)) + 1
    p["p_D"] = p[f"p_state{state}"]
    diagnostics = {
        "n_patients": p["patient_id"].nunique(),
        "n_intervals": len(p),
        "n_observed": len(m),
        "state1_weighted_positivity": rates[0],
        "state2_weighted_positivity": rates[1],
        "delirium_like_state": state,
        "mean_p_D_positive": p.loc[p["Y_bin"].eq(1), "p_D"].mean(),
        "mean_p_D_negative": p.loc[p["Y_bin"].eq(0), "p_D"].mean(),
        "max_probability_sum_error": np.abs(states.sum(axis=1) - 1).max(),
    }
    return p, diagnostics


def build_outcome_design(df, param_names=None, levels=None):
    hour = df["local_hour_bin"].astype(float)
    x = pd.DataFrame(
        {
            "p_D": df["p_D"],
            "pod_day": df["pod_day"],
            "sin1": np.sin(2 * np.pi * hour / 24),
            "cos1": np.cos(2 * np.pi * hour / 24),
        },
        index=df.index,
    )
    age = pd.to_numeric(df["age"], errors="coerce")
    if levels["age_median"] is not None:
        x["age"] = age.fillna(levels["age_median"])
        if levels["age_missing"]:
            x["age_missing"] = age.isna().astype(int)
    for column in ("sex", "surgery_type"):
        values = df[column].astype("string").fillna("Missing")
        if not values.isin(levels[column]).all():
            raise ValueError(f"Unseen {column} level during prediction")
        values = pd.Series(pd.Categorical(values, categories=levels[column]), index=df.index)
        x = pd.concat([x, pd.get_dummies(values, prefix=column, drop_first=True)], axis=1)
    x = sm.add_constant(x, has_constant="add").astype(float)
    return x if param_names is None else x.reindex(columns=param_names, fill_value=0)


def fit_outcome(panel):
    m = panel.loc[panel["O_bin"].eq(1)].copy()
    age = pd.to_numeric(m["age"], errors="coerce")
    levels = {
        c: sorted(m[c].astype("string").fillna("Missing").unique()) for c in ["sex", "surgery_type"]
    }
    levels.update(
        age_median=float(age.median()) if age.notna().any() else None,
        age_missing=bool(age.isna().any()),
    )
    x = build_outcome_design(m, levels=levels)
    if np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
        raise ValueError("Rank-deficient outcome model; inspect constant or collinear covariates")
    result = sm.GLM(m["Y_bin"].astype(int), x, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": m["patient_id"]}
    )
    if (
        not result.converged
        or not np.isfinite(result.params).all()
        or not np.isfinite(result.bse).all()
    ):
        raise RuntimeError("Outcome GLM convergence or covariance failure")
    p = panel.copy()
    p["pY"] = result.predict(build_outcome_design(p, list(result.params.index), levels)).clip(
        1e-6, 1 - 1e-6
    )
    return p, result, levels


def coefficient_table(result):
    ci = result.conf_int()
    return pd.DataFrame(
        {
            "term": result.params.index,
            "coefficient": result.params.values,
            "standard_error": result.bse.values,
            "p_value": result.pvalues.values,
            "odds_ratio": np.exp(result.params.values),
            "ci_low": np.exp(ci.iloc[:, 0].values),
            "ci_high": np.exp(ci.iloc[:, 1].values),
        }
    )


def analyse_circadian_component(
    panel2: pd.DataFrame,
    outcome_res,
    *,
    levels=None,
    measured_only: bool = True,
    grid_step_hours: float = 0.25,
    n_draws: int = 4000,
    random_seed: int = 2026,
):
    if measured_only:
        base_df = panel2[panel2["O_bin"] == 1].copy()
    else:
        base_df = panel2.copy()

    joint_test = outcome_res.wald_test("sin1 = 0, cos1 = 0", scalar=True)

    beta = outcome_res.params
    cov = outcome_res.cov_params()

    b_sin = float(beta["sin1"])
    b_cos = float(beta["cos1"])

    amplitude_logit = float(np.sqrt(b_sin**2 + b_cos**2))
    phase_rad = float(np.mod(np.arctan2(b_sin, b_cos), 2 * np.pi))
    phase_hours = float(24 * phase_rad / (2 * np.pi))
    trough_hours = float((phase_hours + 12) % 24)

    or_peak_vs_trough = float(np.exp(2 * amplitude_logit))

    subcov = cov.loc[["sin1", "cos1"], ["sin1", "cos1"]].to_numpy()
    mean_vec = np.array([b_sin, b_cos])

    rng = np.random.default_rng(random_seed)
    draws = rng.multivariate_normal(mean_vec, subcov, size=n_draws)

    amp_draws = np.sqrt(draws[:, 0] ** 2 + draws[:, 1] ** 2)
    phase_draws = np.mod(np.arctan2(draws[:, 0], draws[:, 1]), 2 * np.pi)
    phase_hours_draws = 24 * phase_draws / (2 * np.pi)

    phase_hours_unwrapped = phase_hours_draws.copy()
    phase_hours_unwrapped[phase_hours_unwrapped - phase_hours > 12] -= 24
    phase_hours_unwrapped[phase_hours_unwrapped - phase_hours < -12] += 24

    amp_ci = np.percentile(amp_draws, [2.5, 97.5])
    phase_ci = np.percentile(phase_hours_unwrapped, [2.5, 97.5])
    or_peak_trough_draws = np.exp(2 * amp_draws)
    or_peak_trough_ci = np.percentile(or_peak_trough_draws, [2.5, 97.5])

    grid_hours = np.arange(0, 24 + 1e-9, grid_step_hours)
    curve_rows = []

    param_names = list(outcome_res.params.index)

    for hh in grid_hours:
        d = base_df.copy()
        d["local_hour_bin"] = hh

        Xh = build_outcome_design(d, param_names=param_names, levels=levels)
        pred = outcome_res.predict(Xh).astype(float)

        curve_rows.append(
            {
                "hour": hh,
                "mean_pY": float(pred.mean()),
                "median_pY": float(np.median(pred)),
                "q25_pY": float(np.quantile(pred, 0.25)),
                "q75_pY": float(np.quantile(pred, 0.75)),
            }
        )

    curve_df = pd.DataFrame(curve_rows)

    peak_idx = curve_df["mean_pY"].idxmax()
    trough_idx = curve_df["mean_pY"].idxmin()

    peak_hour_prob = float(curve_df.loc[peak_idx, "hour"])
    peak_prob = float(curve_df.loc[peak_idx, "mean_pY"])
    trough_hour_prob = float(curve_df.loc[trough_idx, "hour"])
    trough_prob = float(curve_df.loc[trough_idx, "mean_pY"])

    summary_table = pd.DataFrame(
        [
            {
                "sin1_beta": b_sin,
                "sin1_p": float(outcome_res.pvalues["sin1"]),
                "cos1_beta": b_cos,
                "cos1_p": float(outcome_res.pvalues["cos1"]),
                "joint_wald_p_sin1_cos1": float(joint_test.pvalue),
                "amplitude_logit": amplitude_logit,
                "amplitude_logit_ci_low": float(amp_ci[0]),
                "amplitude_logit_ci_high": float(amp_ci[1]),
                "acrophase_hours_logit_scale": phase_hours,
                "acrophase_ci_low_hours": float(phase_ci[0]),
                "acrophase_ci_high_hours": float(phase_ci[1]),
                "trough_hours_logit_scale": trough_hours,
                "OR_peak_vs_trough_from_circadian_component": or_peak_vs_trough,
                "OR_peak_vs_trough_ci_low": float(or_peak_trough_ci[0]),
                "OR_peak_vs_trough_ci_high": float(or_peak_trough_ci[1]),
                "peak_hour_on_probability_scale": peak_hour_prob,
                "peak_mean_pY": peak_prob,
                "trough_hour_on_probability_scale": trough_hour_prob,
                "trough_mean_pY": trough_prob,
            }
        ]
    )

    return summary_table, curve_df, joint_test
