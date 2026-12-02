import numpy as np

from config import SEED
from panel import add_history


def make_masked_panel(panel):
    candidates = panel.loc[panel["O_bin"].eq(1)].groupby("patient_id").filter(lambda x: len(x) >= 2)
    if candidates.empty:
        raise ValueError("No patients with at least two observed intervals")
    held = (
        candidates.groupby("patient_id", group_keys=False)
        .sample(n=1, random_state=SEED)[["patient_id", "bin_index", "Y_bin"]]
        .rename(columns={"Y_bin": "held_Y"})
    )
    p = panel.merge(held, on=["patient_id", "bin_index"], how="left", validate="one_to_one")
    mask = p["held_Y"].notna()
    p.loc[mask, ["Y_obs", "Y_bin"]] = np.nan
    p.loc[mask, "O_bin"] = 0
    return add_history(p.drop(columns="held_Y"), 2), held
