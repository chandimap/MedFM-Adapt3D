"""Optional figure from the released aggregates. Requires Matplotlib."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

LABELS = {
    "center": "Location alone",
    "hu_center": "CT intensity + location",
    "random": "Random encoder",
    "random_center": "Random + location",
    "suprem": "SuPreM encoder",
    "suprem_center": "SuPreM + location",
}
COLORS = ("#626e7b", "#b25b26", "#7289ae", "#31598d", "#509994", "#00675e")
INK = "#152f42"


def render(root, out):
    with (root / "validation.csv").open(encoding="utf-8") as s:
        rows = {(int(r["k"]), r["arm"]): r for r in csv.DictReader(s) if r["group"] == "pooled"}
    bank = json.loads((root / "study.json").read_text(encoding="utf-8"))["primary_paired_dice"]
    main = json.loads((root / "replay.json").read_text(encoding="utf-8"))["primary"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(12, 7.9), facecolor="white")
    fig.text(0.025, 0.951, "A    Reader-centered nodule segmentation", size=16, weight="bold")
    fig.text(
        0.025,
        0.909,
        "Dots show patient-macro Dice. Lines span the means from different support sets.",
        size=11,
    )
    cap = max(0.2, np.ceil(10 * max(float(r["max_fit_dice"]) for r in rows.values())) / 10)
    tick = 0.1 if cap <= 0.55 else 0.2
    for j, k in enumerate([1, 5, 10]):
        ax = fig.add_axes([0.213 + j * 0.263, 0.543, 0.235, 0.267])
        ax.set_title(
            f"{k} labeled patient" + ("s" if k > 1 else ""), loc="left", pad=13, weight="bold"
        )
        ax.set_xlim(0, cap * 1.03)
        ax.set_xticks(np.arange(0, cap + 0.001, tick))
        ax.tick_params(labelsize=10, length=0, pad=6)
        ax.set_ylim(5.6, -0.6)
        ax.set_yticks(range(6), list(LABELS.values()) if j == 0 else [])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE6ED", lw=0.85)
        for i, (arm, c) in enumerate(zip(LABELS, COLORS, strict=True)):
            r = rows[k, arm]
            ax.plot(
                [float(r["min_fit_dice"]), float(r["max_fit_dice"])],
                [i, i],
                color=c,
                lw=3.1,
                alpha=0.70,
                solid_capstyle="round",
            )
            ax.scatter(
                float(r["dice"]), i, color=c, s=89, zorder=4, edgecolors="white", linewidths=1.1
            )
    fig.text(
        0.025,
        0.443,
        "B    Does pretraining help when both models know the location?",
        size=15,
        weight="bold",
    )
    fig.text(
        0.025,
        0.401,
        "Each dot shows a validation patient’s mean difference across five-patient fits.",
        size=11,
    )
    ax = fig.add_axes([0.215, 0.155, 0.723, 0.205])
    bound = max(0.02, np.ceil(100 * max(abs(x) for v in bank.values() for x in v)) / 100)
    ax.set_xlim(-bound * 1.06, bound * 1.06)
    ax.axvline(0, color="#556779", linestyle="--", linewidth=1.2)
    ax.set_ylim(-0.55, 2.55)
    ax.set_yticks(
        [2, 1, 0],
        [
            f"Siemens   (n = {len(bank['siemens'])})",
            f"Toshiba   (n = {len(bank['toshiba'])})",
            "Pooled estimate",
        ],
    )
    ax.set_xticks(np.linspace(-bound, bound, 5))
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E6EA")
    for i, (g, c) in enumerate(zip(["siemens", "toshiba"], ["#31598d", "#b25b26"], strict=True)):
        vals = np.array(bank[g])
        # Deterministic stacking prevents near-equal observations from hiding each other.
        stack = []
        for x in vals:
            options = [0, 0.21, -0.21, 0.42, -0.42, 0.51, -0.51]
            y = next(
                (z for z in options if all(abs(x - v) > 0.05 * bound or z != h for v, h in stack)),
                0,
            )
            stack.append((x, y))
        ax.scatter(
            vals, [2 - i + h for _, h in stack], s=51, color=c, edgecolor="white", zorder=3, lw=0.8
        )
    ax.plot(main["percentile_95"], [0, 0], color=INK, lw=3, solid_capstyle="round")
    ax.scatter(main["mean_difference"], 0, s=71, marker="D", color=INK, edgecolor="white", zorder=3)
    ax.set_xlabel("Change in Dice    (SuPreM + location)  −  (random + location)", labelpad=8)
    fig.text(
        0.025,
        0.029,
        "The 95% interval resamples patients within manufacturer. Results are exploratory.",
        fontsize=10,
        color="#465d6c",
    )
    with out.open("xb") as f:
        fig.savefig(f, dpi=170, format="png", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    render(a.evidence, a.output)
