# Step 5: charts and tables from results/metrics.json.
# Usage: python src/plots.py

import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import KINDS, LinearImages, class_names, relight, to_input

R = json.load(open("results/metrics.json"))
COLORS = {"srgb": "#4C72B0", "linear": "#DD8452", "log": "#55A868"}
LABELS = {"srgb": "sRGB", "linear": "Linear", "log": "Log"}


def acc(kind, prec, cond="original"):
    return 100 * R[f"{kind}_{prec}"]["accuracy"][cond]


# 1. Accuracy FP32 vs INT8, and the drop from quantization
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
x = np.arange(len(KINDS))
a1.bar(x - 0.2, [acc(k, "fp32") for k in KINDS], 0.4, label="FP32", color="#999999")
a1.bar(x + 0.2, [acc(k, "int8") for k in KINDS], 0.4, label="INT8", color=[COLORS[k] for k in KINDS])
a1.set_xticks(x, [LABELS[k] for k in KINDS]); a1.set_ylabel("Top-1 accuracy (%)")
a1.set_title("Test accuracy"); a1.legend()
drops = [acc(k, "fp32") - acc(k, "int8") for k in KINDS]
a2.bar(x, drops, color=[COLORS[k] for k in KINDS])
a2.set_xticks(x, [LABELS[k] for k in KINDS]); a2.set_ylabel("FP32 - INT8 (points)")
a2.set_title("Accuracy lost to quantization"); a2.axhline(0, color="black", lw=0.8)
plt.tight_layout(); plt.savefig("results/accuracy.png", dpi=150); plt.close()

# 2. Stress test: accuracy and consistency vs brightness and color shift
sweeps = {
    "Brightness factor": ([0.25, 0.5, 1, 2, 4],
                          ["bright_x0.25", "bright_x0.5", "original", "bright_x2", "bright_x4"]),
    "Color shift (− blue, + red)": ([-0.5, -0.25, 0, 0.25, 0.5],
                                    ["color_-0.5", "color_-0.25", "original", "color_+0.25", "color_+0.5"]),
}
for metric in ["accuracy", "consistency"]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (xlabel, (xs, conds)) in zip(axes, sweeps.items()):
        for k in KINDS:
            for prec, style in [("fp32", "--"), ("int8", "-")]:
                ys = [100 * R[f"{k}_{prec}"][metric][c] for c in conds]
                ax.plot(xs, ys, style, marker="o", color=COLORS[k], label=f"{LABELS[k]} {prec.upper()}")
        if xlabel.startswith("Bright"):
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(v) for v in xs]); ax.set_xlabel(xlabel); ax.set_ylabel(f"{metric.title()} (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{metric.title()} under lighting changes")
    plt.tight_layout(); plt.savefig(f"results/stress_{metric}.png", dpi=150); plt.close()

# 3. Table: accuracy, size, latency
rows = ["| Model | Original | Dark x0.25 | Bright x4 | Warm +0.5 | Cool -0.5 | Size (MB) | Latency (ms) |",
        "|---|---|---|---|---|---|---|---|"]
for k in KINDS:
    for p in ["fp32", "int8"]:
        r = R[f"{k}_{p}"]
        a = [f"{100 * r['accuracy'][c]:.1f}" for c in ["original", "bright_x0.25", "bright_x4", "color_+0.5", "color_-0.5"]]
        rows.append(f"| {LABELS[k]} {p.upper()} | " + " | ".join(a) + f" | {r['size_mb']:.1f} | {r['latency_ms']:.1f} |")
open("results/summary_table.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

# 4. Example: one test image in each space, normal and darkened x0.25
data = LinearImages("test")
img, label = data[0]
img = img.unsqueeze(0)
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
for row, gains in enumerate([(1, 1, 1), (0.25, 0.25, 0.25)]):
    lin = relight(img, gains)
    for col, k in enumerate(KINDS):
        v = to_input(lin, k)[0].permute(1, 2, 0).numpy()
        if k == "log":
            v = v / np.log(255)            # scale to [0, 1] only for display
        axes[row, col].imshow(np.clip(v, 0, 1))
        axes[row, col].set_title(f"{LABELS[k]}{'' if row == 0 else ' (x0.25 light)'}")
        axes[row, col].axis("off")
fig.suptitle(f"Same photo ({class_names()[label]}) in each input space")
plt.tight_layout(); plt.savefig("results/example_spaces.png", dpi=150); plt.close()

# 5. Flips: images the sRGB INT8 model got wrong in dim light but the log INT8 model got right
P = np.load("results/predictions.npz")
y, names = P["labels"], class_names()
cond = "bright_x0.25"
flips = np.where((P[f"srgb_int8/original"] == y) & (P[f"srgb_int8/{cond}"] != y) & (P[f"log_int8/{cond}"] == y))[0][:4]
if len(flips):
    fig, axes = plt.subplots(1, len(flips), figsize=(3 * len(flips), 3.4), squeeze=False)
    for ax, i in zip(axes[0], flips):
        im = to_input(relight(data[i][0].unsqueeze(0), (0.25,) * 3), "srgb")[0].permute(1, 2, 0).numpy()
        ax.imshow(im); ax.axis("off")
        ax.set_title(f"true: {names[y[i]]}\nsRGB INT8: {names[P[f'srgb_int8/{cond}'][i]]}\n"
                     f"log INT8: {names[P[f'log_int8/{cond}'][i]]}", fontsize=8)
    plt.tight_layout(); plt.savefig("results/flip_examples.png", dpi=150); plt.close()
print(f"saved plots to results/ ({len(flips)} flip examples)")
