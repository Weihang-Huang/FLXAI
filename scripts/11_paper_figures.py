"""Generate the architecture and performance figures for the ver04 paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
    }
)


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x: float, y: float, width: float, height: float, label: str, bold: bool = False) -> None:
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=0.9,
            edgecolor="black",
            facecolor="white",
        )
        ax.add_patch(patch)
        ax.text(
            x + width / 2,
            y + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold" if bold else "normal",
        )

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=0.9,
                color="black",
            )
        )

    box(0.2, 2.1, 1.75, 1.1, "NSL-KDD\nfeatures")
    box(2.55, 3.7, 2.35, 1.1, "XGBoost\nbase classifier")
    box(2.55, 0.4, 2.35, 1.1, "Expert rule\nlayer")
    box(5.55, 2.1, 1.85, 1.1, "Decision\nfusion")
    box(8.0, 2.1, 1.6, 1.1, "Attack /\nnormal", bold=True)

    arrow(1.95, 2.65, 2.55, 4.05)
    arrow(1.95, 2.65, 2.55, 0.75)
    arrow(4.9, 4.05, 5.55, 2.85)
    arrow(4.9, 0.75, 5.55, 2.45)
    arrow(7.4, 2.65, 8.0, 2.65)

    ax.text(2.0, 4.95, "p >= 0.46", ha="center", fontsize=7)
    ax.text(2.0, 0.05, "rule fires", ha="center", fontsize=7)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIGURES / "fig9_hybrid_architecture.png", dpi=300)
    plt.close(fig)


def performance() -> None:
    labels = [
        "XGBoost",
        "Rules",
        "Hybrid",
        "FedAvg\n10k",
        "FedAvg\n41k",
    ]
    means = [0.804, 0.857, 0.936, 0.909, 0.910]
    stds = [0.0, 0.0, 0.005, 0.005, 0.007]

    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    colors = ["#777777", "#999999", "#222222", "#555555", "#555555"]
    bars = ax.bar(labels, means, yerr=stds, capsize=3, color=colors, error_kw={"linewidth": 0.8})
    ax.axhline(0.9, color="black", linestyle="--", linewidth=0.9)
    ax.text(0.02, 0.905, "0.9 target", fontsize=7, transform=ax.get_yaxis_transform())
    ax.set_ylim(0.75, 0.98)
    ax.set_ylabel("Official binary macro-F1")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIGURES / "fig10_hybrid_performance.png", dpi=300)
    plt.close(fig)


def main() -> None:
    architecture()
    performance()
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()