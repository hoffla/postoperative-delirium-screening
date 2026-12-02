from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def generate(seed=417, n=160):
    rng = np.random.default_rng(seed)
    patients, events = [], []
    for i in range(n):
        pid = f"SYN-{i + 1: 04d}"
        age = int(rng.integers(70, 96))
        sex = rng.choice(["F", "M"])
        surgery = rng.choice(
            ["General surgery", "Cardiac surgery", "Orthopaedic surgery", "Neurosurgery"]
        )
        frailty = rng.choice(["Not Frail", "Pre-Frail", "Frail"])
        duration = round(float(rng.uniform(70, 320)), 2)
        los_h = float(rng.uniform(50, 116) if i % 7 == 0 else rng.uniform(125, 320))
        start = pd.Timestamp("2030-01-05 00:00:00") + pd.Timedelta(
            days=int(i % 60), minutes=int(rng.integers(360, 1320))
        )
        dementia = "Yes" if i % 13 == 0 else "No"
        pod = "No delirium" if i % 17 == 0 else "Delirium"
        weight, height = float(rng.uniform(48, 110)), float(rng.uniform(145, 190))
        patients.append(
            dict(
                Pseudonym=pid,
                OutcomeQV_DSM5=pod,
                isDementia=dementia,
                Age=age,
                Gender=sex,
                Weight=round(weight, 1),
                Height=round(height, 1),
                BMI=round(weight / (height / 100) ** 2, 2),
                los=los_h / 24,
                DaysInDelir=round(float(rng.uniform(0.2, 4)), 2),
                AN_Length=duration / 60,
                premedNAS=int(rng.integers(0, 7)),
                CCI=int(rng.integers(2, 10)),
                OutcomePflegeWorse=int(rng.random() < 0.3),
                Fach_Bereich_withCardio=surgery,
                Urgency_CAT=rng.choice(["Yes", "No"]),
                Frailty_CAT=frailty,
                FAS_CAT=int(rng.random() < 0.3),
                majorSurgery=rng.choice(["Yes", "No"]),
                dead="Alive",
                dead_90d=rng.choice(["Alive", "Dead"], p=[0.9, 0.1]),
            )
        )
        if i % 19 == 0:
            continue
        state = int(rng.random() < 0.65)
        for b in range(int(np.ceil(min(los_h, 120) / 2))):
            state = int(rng.random() < (0.83 if state else 0.14))
            count = int(rng.integers(1, 3)) if rng.random() < (0.12 if i % 9 == 0 else 0.42) else 0
            for _ in range(count):
                t = b * 2 + float(rng.uniform(0.02, 1.95))
                if t >= min(los_h, 120):
                    continue
                time = start + pd.Timedelta(seconds=round(t * 3600))
                t = (time - start).total_seconds() / 3600
                probability = (0.72 if state else 0.13) * (1 - 0.05 * (b // 12))
                y = int(rng.random() < probability)
                events.append(
                    dict(
                        patient_id=pid,
                        eval_time=time.isoformat(sep=" "),
                        hours_since_surgery=t,
                        Y=y,
                        ICU=int(rng.random() < 0.3),
                        age=age,
                        sex=sex,
                        frailty_status=frailty,
                        surgery_type=surgery,
                        surgery_duration_min=duration,
                        los=los_h / 24,
                        los_h=los_h,
                    )
                )
    return pd.DataFrame(patients), pd.DataFrame(events)


if __name__ == "__main__":
    patients, screenings = generate()
    patients.to_csv(ROOT / "data" / "synthetic_patients.csv", index=False)
    screenings.to_csv(ROOT / "data" / "synthetic_screenings.csv", index=False)
    print(
        f"Generated {len(patients)} fictional patients and {len(screenings)} fictional screenings"
    )
