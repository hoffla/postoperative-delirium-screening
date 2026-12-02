from math import comb

import numpy as np
import pandas as pd

from config import IMPLEMENTATIONS, SCHEDULES, TIMEZONE


def average_no_detection(values, n):
    values = np.asarray(values, dtype=float)
    n = min(n, len(values))
    products = np.zeros(n + 1)
    products[0] = 1.0
    for value in values:
        for k in range(n, 0, -1):
            products[k] += products[k - 1] * value
    return products[n] / comb(len(values), n)


def clock_appointments(group, bin_hours):
    start = group["surgery_end"].iloc[0]
    end = start + pd.Timedelta(hours=float(group["t_max_h"].iloc[0]))
    dates = pd.date_range(
        start.tz_localize(None).normalize(), end.tz_localize(None).normalize(), freq="D"
    )
    result = {}
    for h in range(24):
        stamps = (dates + pd.to_timedelta(h, unit="h")).tz_localize(
            TIMEZONE, ambiguous="NaT", nonexistent="NaT"
        )
        stamps = stamps[stamps.notna() & (stamps >= start) & (stamps < end)]
        indices = np.floor((stamps - start).total_seconds() / 3600 / bin_hours).astype(int)
        result[h] = set(indices.tolist())
    return result


def probabilities_for_patient(group, bin_hours):
    appointments = clock_appointments(group, bin_hours)
    probabilities = group.set_index("bin_index")["pY"]

    def fixed(hours):
        selected = sorted(set().union(*(appointments[h] for h in hours)))
        return 1 - float(np.prod(1 - probabilities.reindex(selected).to_numpy()))

    results = []
    for n, hours in SCHEDULES.items():
        offset = np.mean(
            [fixed(tuple((h + shift) % 24 for h in hours)) for shift in range(0, 24, bin_hours)]
        )
        random = 1 - np.prod(
            [
                average_no_detection(1 - day["pY"].to_numpy(), n)
                for _, day in group.groupby("pod_day")
            ]
        )
        results.extend((fixed(hours), offset, float(random)))
    if (
        not np.isfinite(results).all()
        or np.any(np.asarray(results) < -1e-10)
        or np.any(np.asarray(results) > 1 + 1e-10)
    ):
        raise ValueError("Invalid schedule probabilities")
    return np.clip(results, 0, 1)


def summarize_bootstrap(matrix, replicates):
    columns = [(n, method) for n in SCHEDULES for method in IMPLEMENTATIONS]
    points = matrix.mean(axis=0)
    low, high = np.quantile(replicates, [0.025, 0.975], axis=0)
    summary = pd.DataFrame(columns, columns=["n_screenings", "implementation"])
    summary = summary.assign(p_detect=points, ci_low=low, ci_high=high, n_boot=len(replicates))
    boot = pd.DataFrame(
        replicates,
        columns=pd.MultiIndex.from_tuples(columns, names=["n_screenings", "implementation"]),
    )
    gain_rows = []
    for method in IMPLEMENTATIONS:
        for n in range(2, 5):
            i, j = columns.index((n, method)), columns.index((n - 1, method))
            lo, hi = np.quantile(replicates[:, i] - replicates[:, j], [0.025, 0.975])
            gain_rows.append((n, method, points[i] - points[j], lo, hi))
    gain = pd.DataFrame(
        gain_rows, columns=["n_screenings", "implementation", "delta_detect", "ci_low", "ci_high"]
    )
    return summary, boot, gain
