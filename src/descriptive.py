import numpy as np
import pandas as pd


def fmt_mean_sd(x: pd.Series) -> str:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return ""
    return f"{x.mean():.2f} ({x.std(ddof=1):.2f})"


def fmt_median_iqr(x: pd.Series) -> str:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return ""
    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    return f"{x.median():.2f} ({q1:.2f}–{q3:.2f})"


def summarize_continuous(df: pd.DataFrame, vars_list: list[str], mode: str) -> pd.DataFrame:
    rows = []
    for var in vars_list:
        if var not in df.columns:
            rows.append(
                {
                    "Variable": var,
                    "Summary": "",
                    "N_valid": 0,
                    "N_missing": len(df),
                }
            )
            continue

        s = df[var]
        valid = pd.to_numeric(s, errors="coerce").notna().sum()
        missing = len(df) - valid

        if mode == "normal":
            summary = fmt_mean_sd(s)
        elif mode == "nonnormal":
            summary = fmt_median_iqr(s)
        else:
            raise ValueError("mode must be 'normal' or 'nonnormal'")

        rows.append(
            {
                "Variable": var,
                "Summary": summary,
                "N_valid": int(valid),
                "N_missing": int(missing),
            }
        )

    return pd.DataFrame(rows)


def summarize_categorical(df: pd.DataFrame, vars_list: list[str]) -> pd.DataFrame:
    rows = []

    for var in vars_list:
        if var not in df.columns:
            rows.append(
                {
                    "Variable": var,
                    "Level": "",
                    "n": 0,
                    "Percent_valid": np.nan,
                    "n_valid": 0,
                    "n_missing": len(df),
                }
            )
            continue

        s = df[var].copy()
        s = s.replace(r"^\s*$", np.nan, regex=True)

        n_valid = s.notna().sum()
        n_missing = s.isna().sum()

        if n_valid == 0:
            rows.append(
                {
                    "Variable": var,
                    "Level": "",
                    "n": 0,
                    "Percent_valid": np.nan,
                    "n_valid": 0,
                    "n_missing": int(n_missing),
                }
            )
            continue

        counts = s.value_counts(dropna=True)

        for level, n in counts.items():
            rows.append(
                {
                    "Variable": var,
                    "Level": level,
                    "n": int(n),
                    "Percent_valid": 100 * n / n_valid,
                    "n_valid": int(n_valid),
                    "n_missing": int(n_missing),
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["Percent_valid"] = out["Percent_valid"].round(1)
        out["n (%)"] = out.apply(
            lambda r: f"{int(r['n'])} ({r['Percent_valid']:.1f}%)"
            if pd.notna(r["Percent_valid"])
            else "",
            axis=1,
        )
    return out


NORMAL = ["Age", "Weight", "Height"]
NONNORMAL = ["los", "DaysInDelir", "AN_Length", "premedNAS", "CCI", "BMI"]
CATEGORICAL = [
    "OutcomePflegeWorse",
    "Gender",
    "Fach_Bereich_withCardio",
    "Urgency_CAT",
    "Frailty_CAT",
    "FAS_CAT",
    "E_PD_EV_KZ10.2",
    "E_PD_EV_KZ10.5",
    "majorSurgery",
    "dead",
    "dead_90d",
]


def descriptive_tables(frame):
    continuous = pd.concat(
        [
            summarize_continuous(frame, NORMAL, "normal").assign(statistic="mean (SD)"),
            summarize_continuous(frame, NONNORMAL, "nonnormal").assign(statistic="median (IQR)"),
        ],
        ignore_index=True,
    )
    categorical = summarize_categorical(frame, CATEGORICAL)
    return continuous, categorical
