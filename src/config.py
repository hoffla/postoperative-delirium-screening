HORIZON = 120
THRESHOLD = 0.80
TIMEZONE = "Europe/Berlin"
ANCHOR_TOLERANCE_SECONDS = 60
EXCLUDE_DEMENTIA = True
N_STARTS = 10
N_BOOT = 2000
BOOT_BATCH = 100
SEED = 2026
TRACE_OPTIMIZER = False
CSV_SEP = ";"

MODEL_SPECS = {
    "A_full": (2, "A_full", 0.95),
    "B_nohistory": (2, "B_nohistory", 0.95),
    "C_simpleTrans": (2, "C_simpleTrans", 0.95),
    "A_full_sticky080": (2, "A_full", 0.80),
    "A_full_sticky099": (2, "A_full", 0.99),
    "A_full_1h": (1, "A_full", 0.95),
}

SCHEDULES = {
    1: (8,),
    2: (8, 20),
    3: (8, 14, 20),
    4: (8, 12, 16, 20),
}

IMPLEMENTATIONS = ("fixed", "offset_avg", "random_uniform")

BASELINE = ["age", "sex", "surgery_type"]
