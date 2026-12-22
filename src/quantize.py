# Step 3: post-training INT8 quantization of each trained model.
# Saves both FP32 and INT8 as TorchScript so they can be measured the same way.
# Usage: python src/quantize.py

import warnings

import torch
from torch.utils.data import DataLoader

from common import KINDS, CROP, LinearImages, build_model, class_names, to_input

warnings.filterwarnings("ignore")
torch.backends.quantized.engine = "qnnpack"   # INT8 engine for ARM (Apple Silicon)
CALIB_IMAGES = 500

calib_loader = DataLoader(LinearImages("train"), batch_size=50, shuffle=True,
                          generator=torch.Generator().manual_seed(0))
example = torch.rand(1, 3, CROP, CROP)

for kind in KINDS:
    model = build_model(len(class_names()))
    model.load_state_dict(torch.load(f"models/{kind}_fp32.pt", map_location="cpu"))
    model.eval()
    torch.jit.save(torch.jit.trace(model, to_input(example, kind)), f"models/{kind}_fp32.ts")

    # Fuse conv+bn+relu, insert observers, show calibration images, convert to INT8
    model.fuse_model()
    model.qconfig = torch.ao.quantization.get_default_qconfig("qnnpack")
    torch.ao.quantization.prepare(model, inplace=True)
    seen = 0
    with torch.no_grad():
        for x, _ in calib_loader:
            model(to_input(x, kind))
            seen += len(x)
            if seen >= CALIB_IMAGES:
                break
    torch.ao.quantization.convert(model, inplace=True)

    torch.jit.save(torch.jit.trace(model, to_input(example, kind)), f"models/{kind}_int8.ts")
    print(f"[{kind}] quantized with {seen} calibration images")
