"""Camera-ready supplementary mechanism and calibration figure."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
angle = json.loads((ROOT / "common-support-continuous-angle.json").read_text())
calibration = json.loads((ROOT / "common-support-calibration.json").read_text())["summary"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
})

colors = {"24": "#0072B2", "30": "#D55E00", "42": "#009E73"}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05))

degrees = np.arange(0, 91, 10)
axes[0].plot(degrees, np.cos(np.deg2rad(degrees)), color="#222222", linestyle="--",
             linewidth=1.4, label=r"hard support: $\cos\theta$")
for horizon in ("24", "30", "42"):
    rows = angle[horizon]["0.1"]
    axes[0].plot(degrees, [row["soft_transport_ratio"] for row in rows], marker="o",
                 markersize=2.7, linewidth=1.1, color=colors[horizon], label=f"soft, H={horizon}")
axes[0].set_title("(a) Geometric attenuation")
axes[0].set_xlabel(r"Principal angle $\theta$")
axes[0].set_ylabel("Relative transport")
axes[0].set_xticks((0, 30, 60, 90))
axes[0].set_ylim(-0.03, 1.08)
axes[0].grid(alpha=0.2, linewidth=0.5)
axes[0].legend(frameon=False, loc="lower left")

for horizon in ("24", "30", "42"):
    rows = angle[horizon]["0.1"]
    gain = [row["metrics"]["local"]["crps"] - row["metrics"]["full"]["crps"] for row in rows]
    axes[1].plot(degrees, gain, marker="o", markersize=2.7, linewidth=1.1,
                 color=colors[horizon], label=f"H={horizon}")
axes[1].axhline(0, color="#555555", linewidth=0.8)
axes[1].set_title("(b) Gain over local law")
axes[1].set_xlabel(r"Principal angle $\theta$")
axes[1].set_ylabel("Aggregate CRPS reduction")
axes[1].set_xticks((0, 30, 60, 90))
axes[1].grid(alpha=0.2, linewidth=0.5)

order = ("traffic", "electricity", "solar", "exchange", "wiki", "taxi")
labels = ("Traffic", "Electricity", "Solar", "Exchange", "Wiki", "Taxi")
x = np.arange(len(order))
before = [calibration[name]["uncalibrated"]["coverage"]["0.9"] for name in order]
after = [calibration[name]["calibrated"]["coverage"]["0.9"] for name in order]
width = 0.34
axes[2].bar(x - width / 2, before, width, color="#9ECAE1", edgecolor="#3978A8", linewidth=0.5,
            label="Original")
axes[2].bar(x + width / 2, after, width, color="#74C476", edgecolor="#238B45", linewidth=0.5,
            label="Calibrated")
axes[2].axhline(0.9, color="#D55E00", linestyle="--", linewidth=1.0, label="Nominal 0.90")
axes[2].set_title("(c) Validation-only calibration")
axes[2].set_ylabel("Empirical 90% coverage")
axes[2].set_xticks(x, labels, rotation=35, ha="right")
axes[2].set_ylim(0.45, 1.0)
axes[2].grid(axis="y", alpha=0.2, linewidth=0.5)
axes[2].text(0.02, 0.97, "Original", color="#3978A8", transform=axes[2].transAxes,
             va="top", fontsize=7)
axes[2].text(0.27, 0.97, "Calibrated", color="#238B45", transform=axes[2].transAxes,
             va="top", fontsize=7)
axes[2].text(0.62, 0.97, "--  nominal", color="#D55E00", transform=axes[2].transAxes,
             va="top", fontsize=7)

fig.tight_layout(w_pad=1.2)
fig.savefig(ROOT / "common_support_supplement.pdf", bbox_inches="tight")
fig.savefig(ROOT / "common_support_supplement.png", dpi=220, bbox_inches="tight")
