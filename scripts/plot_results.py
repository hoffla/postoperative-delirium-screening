import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

STYLES = {
    "fixed": ("Fixed schedule", "#355C7D", "o"),
    "offset_avg": ("Offset-averaged schedule", "#808080", "s"),
    "random_uniform": ("Random-uniform schedule", "#202020", "D"),
}


def save(fig, path, extension):
    fig.tight_layout()
    options = {"pil_kwargs": {"compression": "tiff_lzw"}} if extension == "tif" else {}
    fig.savefig(path.with_suffix("." + extension), dpi=300, facecolor="white", **options)
    plt.close(fig)


def plot_results(run, extension="png"):
    out = run / "figures"
    out.mkdir(exist_ok=True)
    detection = pd.read_csv(run / "detection.csv").query("model == 'A_full'")
    gain = pd.read_csv(run / "incremental_gain.csv")
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for method, (label, color, marker) in STYLES.items():
            g = detection.loc[detection.implementation.eq(method)].sort_values("n_screenings")
            x, y, lo, hi = (
                g[c].to_numpy() for c in ("n_screenings", "p_detect", "ci_low", "ci_high")
            )
            ax.fill_between(x, lo, hi, color=color, alpha=0.12)
            ax.plot(x, y, color=color, marker=marker, label=label)
        ax.axhline(0.8, color="black", linestyle="--", linewidth=0.8)
        bottom = 0.5 if detection.ci_low.min() >= 0.5 else 0
        ax.set(
            xticks=[1, 2, 3, 4],
            ylim=(bottom, 1),
            xlabel="Screenings per day",
            ylabel="Estimated detection probability",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False)
        save(fig, out / "Fig3", extension)

        fig, ax = plt.subplots(figsize=(6.4, 4))
        for offset, (method, (label, color, marker)) in zip((-0.13, 0, 0.13), STYLES.items()):
            g = gain.loc[gain.implementation.eq(method)].sort_values("n_screenings")
            x = g.n_screenings.to_numpy() + offset
            ax.vlines(x, 100 * g.ci_low, 100 * g.ci_high, color=color)
            ax.scatter(x, 100 * g.delta_detect, marker=marker, color=color, label=label)
        ax.set(
            xticks=[2, 3, 4],
            xticklabels=["1 to 2", "2 to 3", "3 to 4"],
            ylim=(min(0, 100 * gain.ci_low.min()), max(20, 110 * gain.ci_high.max())),
            xlabel="Increase in daily screening frequency",
            ylabel="Incremental gain (percentage points)",
        )
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.legend(frameon=False)
        save(fig, out / "Fig4", extension)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--format", choices=["png", "tif", "svg", "pdf"], default="png")
    args = parser.parse_args()
    plot_results(args.run, args.format)
