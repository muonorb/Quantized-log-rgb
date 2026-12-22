# Figures for the report (run from report/): ../.venv/bin/python make_figures.py
import os, sys, json
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RUN = "../extra_imagenette/cluster_224"
sys.path.insert(0, os.path.abspath("../src"))
import os; os.chdir(RUN); from common import LinearImages, relight, to_input; os.chdir("../../report")

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})
C = {"srgb": "#7A869E", "linear": "#E08A3C", "log": "#1F8A7A"}
L = {"srgb": "sRGB", "linear": "Linear", "log": "Log"}
R = json.load(open(f"{RUN}/results/metrics.json"))

# Lighting sweeps: accuracy vs brightness and colour shift (FP32 dashed, INT8 solid)
sweeps = [("Brightness factor $k$", [0.25, 0.5, 1, 2, 4], ["bright_x0.25", "bright_x0.5", "original", "bright_x2", "bright_x4"], True),
          ("Color shift $s$ (blue $\\leftarrow$ $\\rightarrow$ red)", [-0.5, -0.25, 0, 0.25, 0.5], ["color_-0.5", "color_-0.25", "original", "color_+0.25", "color_+0.5"], False)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
for ax, (xl, xs, conds, logx) in zip(axes, sweeps):
    for k in C:
        ax.plot(xs, [100 * R[f"{k}_fp32"]["accuracy"][c] for c in conds], "--", color=C[k], lw=1.0)
        ax.plot(xs, [100 * R[f"{k}_int8"]["accuracy"][c] for c in conds], "-o", color=C[k], lw=1.4, ms=3, label=f"{L[k]} INT8")
    if logx: ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(v) for v in xs]); ax.set_xlabel(xl); ax.set_ylabel("Top-1 accuracy (%)"); ax.grid(alpha=0.25, lw=0.4)
    ax.set_ylim(60, 94)
axes[1].plot([], [], "--", color="0.4", lw=1.0, label="FP32 (dashed)")
axes[1].legend(fontsize=7, frameon=False, loc="lower center", ncol=2)
plt.tight_layout(); plt.savefig("figures/lighting.pdf"); plt.close()

# Pipeline diagram
fig, ax = plt.subplots(figsize=(7.0, 0.9)); ax.axis("off"); ax.set_xlim(-1, 103); ax.set_ylim(0, 14)
boxes = ["8-bit sRGB JPEG", "Inverse sRGB\nto linear, 256 px", "sRGB / linear /\nlog input", "ResNet18, FP32\n100 epochs", "Post-training\nINT8 quantization", "Evaluate under\n9 lightings"]
w, gap = 15.2, 2.3
for n, t in enumerate(boxes):
    x = n * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 2), w, 10, boxstyle="round,pad=0.2,rounding_size=1.0", fc="#E4F1EE" if "INT8" in t else "#F2F2F2", ec="#555555", lw=0.6))
    ax.text(x + w / 2, 7, t, ha="center", va="center", fontsize=5.8)
    if n: ax.annotate("", xy=(x - 0.4, 7), xytext=(x - gap + 0.4, 7), arrowprops=dict(arrowstyle="->", lw=0.7, color="#555555"))
plt.savefig("figures/pipeline.pdf", bbox_inches="tight", pad_inches=0.02); plt.close()

# Dim-light examples: sRGB INT8 wrong, log INT8 right at k = 0.25
names = open(f"{RUN}/data/processed/classes.txt").read().split()
P = np.load(f"{RUN}/results/predictions.npz"); y = P["labels"]
os.chdir(RUN); data = LinearImages("test"); os.chdir("../../report")
picks = [1, 1142, 1545, 3536]
fig, axes = plt.subplots(1, 4, figsize=(3.5, 1.35))
for ax, i in zip(axes, picks):
    im = to_input(relight(data[i][0].unsqueeze(0), (0.25,) * 3), "srgb")[0].permute(1, 2, 0).numpy()
    ax.imshow(im); ax.axis("off")
    ax.set_title(f"sRGB: {names[P['srgb_int8/bright_x0.25'][i]].replace('_', ' ')}\nlog: {names[P['log_int8/bright_x0.25'][i]].replace('_', ' ')}", fontsize=5.5)
plt.tight_layout(pad=0.2); plt.savefig("figures/flips.pdf", dpi=300); plt.close()
print("figures done")
