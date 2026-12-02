import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from plot_results import save

BLUE, INK, PALE, GREY = "#315B7D", "#243746", "#EDF3F7", "#F4F5F6"


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fill="white", edge=BLUE):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.015,rounding_size=0.04",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1,
        )
    )


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, color=BLUE, linewidth=1.1)
    )


def cohort_flow(audit, output):
    pod = int(audit["confirmed_POD"])
    eligible = int(audit["eligible_after_dementia_rule"])
    available = int(audit["eligible_with_valid_timestamps"])
    included = int(audit["analytic_cohort"])
    nodes = [
        ("Adjudicated postoperative delirium", pod),
        ("Eligible after dementia rule", eligible),
        ("Patients with available event data", available),
        ("Final analytic cohort", included),
    ]
    reasons = [
        ("Dementia or unknown dementia status", pod - eligible),
        ("No available eligible event data", eligible - available),
        ("Did not meet screening inclusion criteria", available - included),
    ]
    if any(n < 0 for _, n in reasons):
        raise ValueError("Invalid cohort counts")
    fig, ax = canvas(7.2, 4.8)
    for i, (label, n) in enumerate(nodes):
        y = 4.25 - i * 1.2
        final = i == len(nodes) - 1
        box(ax, 0.15, y - 0.36, 3.45, 0.72, BLUE if final else "white")
        color = "white" if final else INK
        ax.text(1.875, y + 0.10, label, ha="center", va="center", fontsize=9, color=color)
        ax.text(
            1.875,
            y - 0.15,
            f"n = {n:,}",
            ha="center",
            va="center",
            fontsize=10,
            color=color,
            fontweight="bold",
        )
        if not final:
            reason, count = reasons[i]
            arrow(ax, (1.875, y - 0.38), (1.875, y - 0.82))
            arrow(ax, (1.875, y - 0.60), (3.86, y - 0.60))
            box(ax, 3.89, y - 0.94, 3.1, 0.68, GREY, "#A0ADB8")
            ax.text(
                4.02,
                y - 0.49,
                f"Excluded (n = {count:,})",
                fontsize=9,
                weight="bold",
                color=INK,
                va="center",
            )
            ax.text(4.02, y - 0.72, reason, fontsize=8, color=INK, va="center")
    save(fig, output / "Fig2_analysis_flow")


def workflow(output):
    stages = [
        (
            "Cohort selection",
            "Adjudicated POD; no documented dementia; adequate screening coverage.",
        ),
        (
            "Screening records",
            "Retain eligible assessments; assign 1, 0.5 or 0 points per postoperative day.\nFinal partial discharge day receives 1 point.",
        ),
        (
            "Longitudinal panel",
            "Time zero = end of surgery; follow-up until discharge or 120 h.\n2-hour intervals: positive, negative or unobserved.",
        ),
        (
            "Latent-state estimation",
            "Two-state HMM with temporal and screening-history covariates.\nPosterior probability of delirium-like state: $p_D$.",
        ),
        (
            "Outcome regression",
            "Binomial regression in observed intervals; patient-clustered standard errors.\nEstimated interval-level screening positivity: $p_Y$.",
        ),
        (
            "Analytical schedule evaluation",
            "Fixed, offset-averaged and random-uniform schedules; 1–4 screenings/day.\nDetection = 1 minus the product of negative-screen probabilities.\nPaired patient bootstrap: 2,000 replicates, conditional on fitted models.",
        ),
        (
            "Sensitivity and internal validation",
            "Alternative HMM specifications, 1-hour bins and LOS ≥120 h.\nMasked-screen validation: refit both models and score withheld outcomes.",
        ),
    ]
    fig, ax = canvas(7.2, 8.4)
    for i, (title, body) in enumerate(stages):
        y = 7.95 - i * 1.13
        h = 1.02
        box(ax, 0.15, y - h + 0.22, 6.9, h, PALE if i == 6 else "white")
        box(ax, 0.3, y - 0.20, 0.42, 0.38, BLUE)
        ax.text(
            0.51,
            y - 0.01,
            str(i + 1),
            color="white",
            fontsize=11,
            weight="bold",
            ha="center",
            va="center",
        )
        ax.text(0.86, y - 0.01, title, fontsize=11, weight="bold", color=BLUE, va="center")
        ax.text(0.86, y - 0.29, body, fontsize=8.8, color=INK, va="top", linespacing=1.25)
    save(fig, output / "Fig1_workflow")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    output = args.run / "figures"
    output.mkdir(exist_ok=True)
    with (args.run / "tables/cohort_flow.json").open(encoding="utf-8") as stream:
        cohort_flow(json.load(stream), output)
    workflow(output)
