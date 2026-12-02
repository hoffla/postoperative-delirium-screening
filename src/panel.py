import numpy as np
import pandas as pd

from config import BASELINE, HORIZON


def add_history(panel, bin_hours):
    p = panel.sort_values(["patient_id", "bin_index"]).reset_index(drop=True).copy()
    group = p["patient_id"]
    last_y = p["Y_obs"].groupby(group).ffill().groupby(group).shift()
    last_bin = p["bin_index"].where(p["O_bin"].eq(1)).groupby(group).ffill().groupby(group).shift()
    elapsed = (p["bin_index"] - last_bin) * bin_hours
    for name, values in [("last_Y", last_y), ("time_since_last_meas_h", elapsed)]:
        p[f"{name}_missing"] = values.isna().astype(int)
        p[name] = values.fillna(0)
    for hours in (6, 12, 24, 48):
        window = hours // bin_hours
        p[f"n_meas_prev_{hours}h"] = (
            p["O_bin"]
            .groupby(group)
            .transform(lambda x: x.shift(1, fill_value=0).rolling(window, min_periods=1).sum())
        )
    p["sin1"] = np.sin(2 * np.pi * p["local_hour_bin"] / 24)
    p["cos1"] = np.cos(2 * np.pi * p["local_hour_bin"] / 24)
    p["ID"] = p["patient_id"]
    return p


def build_panel(events, bin_hours):
    p = events[["patient_id", "los_h", "t_max_h", "surgery_end", *BASELINE]].drop_duplicates(
        "patient_id"
    )
    grid = pd.DataFrame({"bin_index": np.arange(HORIZON // bin_hours)})
    grid["bin_start_hours"] = grid["bin_index"] * bin_hours
    panel = p.merge(grid, how="cross")
    panel = panel.loc[panel["bin_start_hours"].lt(panel["t_max_h"])].copy()
    panel["pod_day"] = (panel["bin_start_hours"] // 24).astype(int)
    clock = panel["surgery_end"] + pd.to_timedelta(panel["bin_start_hours"], unit="h")
    panel["local_hour_bin"] = clock.dt.hour + clock.dt.minute / 60 + clock.dt.second / 3600
    d = events.copy()
    if not (d["hours_since_surgery"].ge(0) & d["hours_since_surgery"].lt(d["t_max_h"])).all():
        raise ValueError("Events outside follow-up")
    d["bin_index"] = (d["hours_since_surgery"] // bin_hours).astype(int)
    agg = d.groupby(["patient_id", "bin_index"], as_index=False).agg(
        Y_bin=("Y", "max"), n_events=("Y", "size")
    )
    panel = panel.merge(agg, on=["patient_id", "bin_index"], how="left", validate="one_to_one")
    panel["O_bin"] = panel["Y_bin"].notna().astype(int)
    panel["n_events"] = panel["n_events"].fillna(0).astype(int)
    if panel["n_events"].sum() != len(events):
        raise ValueError("Event loss in panel construction")
    panel["Y_obs"] = panel["Y_bin"]
    return add_history(panel, bin_hours)


def panel_diagnostics(panel):
    return {
        "patients": panel["patient_id"].nunique(),
        "intervals": len(panel),
        "observed_intervals": int(panel["O_bin"].sum()),
        "observed_fraction": float(panel["O_bin"].mean()),
        "positive_intervals": int(panel["Y_obs"].eq(1).sum()),
        "screenings": int(panel["n_events"].sum()),
    }
