# Step 4: measure all 6 models (3 inputs x FP32/INT8) on CPU.
# Accuracy, model size, latency, and the lighting stress test.
# Usage: python src/evaluate.py

import os
import json
import time
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import KINDS, CROP, LinearImages, relight, to_input

warnings.filterwarnings("ignore")
torch.backends.quantized.engine = "qnnpack"

# Lighting conditions, applied to the linear image as (R, G, B) gains
CONDITIONS = {"original": (1, 1, 1)}
for b in [0.25, 0.5, 2, 4]:
    CONDITIONS[f"bright_x{b}"] = (b, b, b)
for s in [-0.5, -0.25, 0.25, 0.5]:            # s > 0 warmer (more red), s < 0 cooler (more blue)
    CONDITIONS[f"color_{s:+}"] = (1 + s, 1, 1 - s)

test = DataLoader(LinearImages("test"), batch_size=64)
labels = torch.tensor([y for _, y in test.dataset])


def predict(model, kind, gains):
    preds = []
    with torch.no_grad():
        for x, _ in test:
            preds.append(model(to_input(relight(x, gains), kind)).argmax(1))
    return torch.cat(preds)


def latency_ms(model, kind, runs=100):
    x = to_input(torch.rand(1, 3, CROP, CROP), kind)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        t = time.perf_counter()
        for _ in range(runs):
            model(x)
    return (time.perf_counter() - t) / runs * 1000


results, all_preds = {}, {}
for kind in KINDS:
    for prec in ["fp32", "int8"]:
        name = f"{kind}_{prec}"
        path = f"models/{name}.ts"
        model = torch.jit.load(path).eval()

        preds = {c: predict(model, kind, g) for c, g in CONDITIONS.items()}
        base = preds["original"]
        results[name] = dict(
            kind=kind, precision=prec,
            size_mb=os.path.getsize(path) / 1e6,
            latency_ms=latency_ms(model, kind),
            accuracy={c: (p == labels).float().mean().item() for c, p in preds.items()},
            consistency={c: (p == base).float().mean().item() for c, p in preds.items()},
        )
        all_preds.update({f"{name}/{c}": p.numpy() for c, p in preds.items()})
        print(f"{name:12s} acc {results[name]['accuracy']['original']:.3f}  "
              f"size {results[name]['size_mb']:.1f} MB  {results[name]['latency_ms']:.1f} ms")

json.dump(results, open("results/metrics.json", "w"), indent=1)
np.savez("results/predictions.npz", labels=labels.numpy(), **all_preds)
print("saved results/metrics.json")
