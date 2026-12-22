# Does the Log RGB Advantage Survive Quantization?

**Log RGB inputs for 8-bit edge classifiers**: an independent research project testing whether the
accuracy and lighting robustness of log RGB images survive whole-network INT8 quantization.

📄 **[Read the paper (PDF)](report/main.pdf)** · Akashdeep Gangatkar Madhusudhan · Northeastern University, Seattle · December 2026

<p align="center">
  <img src="assets/lighting_robustness.png" width="900" alt="Accuracy under brightness and color changes for sRGB, linear and log models, FP32 and INT8">
</p>

> **TL;DR.** Three ResNet18 models were trained from scratch on sRGB, linear and log versions of the
> same images, then converted to 8-bit integers. The **log model is the most accurate (91.5%) both
> before and after quantization**, and **the most robust to lighting changes** (87.5% at a quarter of
> the light, against 65.9% for sRGB). Quantization shrinks every model **4×** (44.9 MB → 11.3 MB) and
> changes the number of correct test predictions by **at most two images out of 3,925**.

---

## Motivation

<img align="right" src="assets/shadow_maskrcnn.jpg" width="330" alt="Mask R-CNN detecting an apple's shadow as a second apple">

Lighting changes pixel values even when nothing in the scene changes. A COCO-pretrained Mask R-CNN
finds the apple on the right with 99.8% confidence, and also labels its **shadow as a second apple**
with 21% confidence.

**Log RGB** offers a different way to represent the input. A pixel is roughly *reflectance ×
illumination*, and a logarithm turns that product into a sum: dimming the light or changing its color
becomes a **constant shift** in log space instead of a multiplication. Prior work (Maxwell et al.,
BMVC 2023; *Logarithmic Lenses*, CVPR 2024) showed that networks trained on log RGB are more accurate
and more tolerant of lighting changes than networks trained on sRGB.

Those results used **full-precision (FP32)** networks. Phones, drones and cars run **quantized**
networks, whose weights and activations are 8-bit integers. Whether the log advantage survives that
step had not been tested. This project tests it.

<br clear="right">

<p align="center">
  <img src="assets/log_intuition.png" width="820" alt="A red and a green surface in sun and shadow: only in log space does the gap between them stay constant">
  <br><sub>A red surface (reflectance 0.60) and a green surface (0.20) in sun and in shadow (half the light). Only in log
  space does the difference between them stay the same (ln 3 = 1.10), so a network sees the same contrast under both lights.</sub>
</p>

## Method

<p align="center">
  <img src="assets/pipeline.png" width="900" alt="Pipeline: 8-bit sRGB JPEG → inverse sRGB to linear → sRGB/linear/log input → ResNet18 FP32 → INT8 quantization → evaluation under 9 lightings">
</p>

1. **Data.** [Imagenette](https://github.com/fastai/imagenette) (10 ImageNet classes, 320 px):
   8,522 training / 947 development / 3,925 test images. Each JPEG is converted to **pseudo-linear**
   RGB by undoing the sRGB curve, resized and center-cropped to 256 px in linear space, and stored
   once as 16-bit data.
2. **Three input spaces from the same pixels.**
   - **sRGB**: the standard sRGB curve, 8-bit, divided by 255
   - **linear**: the 8-bit linear value divided by 255
   - **log**: `ln(clip(v, 1, 255))` on the 8-bit linear value, range 0 to 5.54, with no mean
     subtraction (Logarithmic Lenses found that normalizing log inputs hurts training)
3. **Training.** Quantizable torchvision **ResNet18** (11.2M parameters) **from scratch**. ImageNet
   weights were learned from sRGB and would favour it. 100 epochs, batch 32, random 224 px crops and
   flips done in linear space. Each input uses the optimizer settings reported for it in Logarithmic
   Lenses (SGD for sRGB and linear, Adam with ε = 0.1 for log), and the best development checkpoint
   is kept.
4. **Quantization.** PyTorch eager-mode **post-training static INT8** with the `qnnpack` backend (the
   ARM backend used on phones): conv-BN-ReLU fusion, histogram observers, 500 calibration images.
   Weights, activations and the network input are all 8-bit.
5. **Evaluation.** All six models (3 inputs × FP32/INT8) run on the **CPU of an Apple M3 Pro** as the
   edge device. Each model is tested on the clean test set and under **8 lighting changes applied in
   linear space**, so every model sees the same physical scene: brightness ×0.25, ×0.5, ×2, ×4 and
   color shifts (1+s, 1, 1−s) with s = ±0.25, ±0.5.

<p align="center">
  <img src="assets/input_spaces.jpg" width="560" alt="The same photo in sRGB, linear and log, at normal light and at a quarter of the light">
</p>

## Results

### Accuracy, size and latency (3,925 test images)

| Input | Model | Accuracy | Correct | Size | Latency (M3 Pro CPU) |
|---|---|:---:|:---:|:---:|:---:|
| sRGB | FP32 | 82.24% | 3,228 | 44.9 MB | 9.9 ms |
| sRGB | INT8 | 82.29% | 3,230 | 11.3 MB | 8.6 ms |
| Linear | FP32 | 89.78% | 3,524 | 44.9 MB | 10.2 ms |
| Linear | INT8 | 89.76% | 3,523 | 11.3 MB | 8.6 ms |
| **Log** | FP32 | **91.52%** | 3,592 | 44.9 MB | 11.2 ms |
| **Log** | **INT8** | **91.49%** | 3,591 | **11.3 MB** | **8.6 ms** |

### Robustness to lighting (INT8 models)

| Input | Dark ×0.25 | ×0.5 | ×2 | Bright ×4 | Cool −0.5 | −0.25 | +0.25 | Warm +0.5 | **Mean** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| sRGB | 65.9 | 77.7 | 79.2 | 68.2 | 70.6 | 80.0 | 80.6 | 72.7 | 74.4 |
| Linear | 79.1 | 87.3 | 87.6 | 78.2 | 83.3 | 88.5 | 88.4 | 85.2 | 84.7 |
| **Log** | **87.5** | **90.2** | **90.2** | **85.3** | **87.8** | **90.9** | **91.2** | **89.7** | **89.1** |

Prediction **consistency** (same answer as on the unmodified image), averaged over the 8 lighting
changes: **93.9% for log**, 88.8% for linear, 81.7% for sRGB.

<p align="center">
  <img src="assets/dim_light_examples.png" width="760" alt="Test photos at a quarter brightness: INT8 sRGB is wrong, INT8 log is right">
  <br><sub>At a quarter of the light, 671 test images (17.1%) are misclassified by the 8-bit sRGB model but classified correctly by the 8-bit log model.</sub>
</p>

### Key findings

- **The log advantage survives quantization.** INT8 log differs from FP32 log by a single correct
  prediction, and it stays the most accurate model under every lighting change tested.
- **Quantization is nearly free in accuracy.** Averaged over all nine conditions, INT8 changes
  accuracy by −0.08, +0.11 and −0.01 points (sRGB, linear, log). The FP32 and INT8 curves overlap.
- **Log predictions are more stable under quantization.** Quantization changes the predicted class
  of 108 sRGB images but only 17 log images, even though both net accuracies barely move.
- **4× smaller, faster on CPU.** 44.9 MB → 11.3 MB (3.96×) for every input; latency falls from
  9.9-11.2 ms to 8.6 ms on the M3 Pro (1.14-1.31×), and 1.7× in the 128 px experiment.
- **Reproduced at a second scale.** A separate run at 128 px with 30 epochs on a laptop GPU shows the
  same ordering: INT8 accuracy is 86.3% for log, 80.7% for linear and 76.8% for sRGB; at a quarter
  of the light it is 78.2% for log against 60.1% for sRGB.

### Limitations

These results are reported with their caveats (see Section VI of the paper):

- Log inputs are **pseudo-log**, derived from 8-bit JPEGs, not true log RGB from RAW sensor data.
- The optimizer differs by input (Adam for log, SGD for sRGB and linear, following prior work), so
  part of the accuracy gap may come from the optimizer.
- One random seed per configuration; the 128 px run reproduces the pattern but is not a
  multi-seed study.
- Lighting changes are global, not spatially varying cast shadows.
- 8-bit post-training quantization, one architecture, one main hardware platform.

## Compute

Training was done on two platforms:

| Run | Hardware | Setup | Time |
|---|---|---|---|
| **Main** (`cluster_224`) | NVIDIA H200 GPU on a university HPC cluster (Slurm) | 224 px crops, 100 epochs, three models in parallel as a job array | about 6 min per model (3.6-4.0 s per epoch) |
| **Second** (`laptop_128`) | Apple M3 Pro laptop GPU (MPS) | 128 px crops from 144 px images, 30 epochs | about 50 min for the whole pipeline |

Quantization, evaluation, latency measurements and the live demo run on the laptop CPU.

## Repository layout

```
.
├── src/
│   ├── common.py              # input-space conversions, dataset, ResNet18, per-input optimizer settings
│   ├── train.py               # trains ResNet18 on one input space
│   ├── quantize.py            # post-training static INT8 quantization of all three models
│   ├── evaluate.py            # accuracy, consistency, size and latency under 9 lighting conditions
│   ├── plots.py               # charts and summary table
│   └── prepare_data.py        # loader for RAW10 linear TIFFs (prepared for future RAW experiments)
├── extra_imagenette/
│   ├── prepare_imagenette.py  # Imagenette JPEG → pseudo-linear 256 px + train/dev/test split
│   ├── train_all.sbatch       # Slurm job array: the 3 models in parallel on 3 GPUs
│   ├── data/processed/classes.txt
│   ├── cluster_224/           # MAIN RUN (224 px, 100 epochs, H200)
│   │   ├── demo.py            # live demo with light and color sliders
│   │   ├── models/            # the three trained INT8 models (11.3 MB each)
│   │   └── results/           # metrics, training histories, predictions, charts, logs
│   └── laptop_128/            # SECOND RUN (128 px, 30 epochs, laptop)
│       ├── run_laptop.sh
│       └── results/
├── hpc/setup_env.sh           # one-time PyTorch (CUDA) setup on a Slurm cluster
├── report/                    # paper: main.pdf, LaTeX source, bibliography, figures, figure script
├── assets/                    # images used in this README
└── requirements.txt
```

## Reproducing the results

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Training uses a GPU if one is available (CUDA or Apple MPS) and falls back to the CPU. INT8
quantization and evaluation run on the CPU with PyTorch's `qnnpack` engine. If your PyTorch build
does not list `qnnpack` in `torch.backends.quantized.supported_engines` (some x86 builds), change it to
`fbgemm` in `src/quantize.py`, `src/evaluate.py` and `extra_imagenette/cluster_224/demo.py`.

### 1. Download and prepare Imagenette

Imagenette is public and is not stored in this repository.

```bash
cd extra_imagenette
curl -L -o imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar -xzf imagenette2-320.tgz && rm imagenette2-320.tgz
python prepare_imagenette.py        # writes data/processed/ (about 5 GB), 1-2 minutes

for run in cluster_224 laptop_128; do
  mkdir -p $run/data $run/models $run/results
  ln -sfn ../../data/processed $run/data/processed
done
```

### 2. Try the live demo (uses the included INT8 models, no training needed)

```bash
cd extra_imagenette/cluster_224
python demo.py
```

- **Click a thumbnail or press 0-9**: a test photo shown at a quarter of the light, where 8-bit sRGB
  is wrong and 8-bit log is right
- **Light slider**: brightness ×0.25 to ×4. **Color slider**: bluer to warmer
- **N**: random test photo, **F**: random dim-light example, **Q**: quit

Each panel shows what that model sees (sRGB, linear, log) and its live 8-bit prediction, green if
correct and red if wrong.

### 3. Train, quantize and evaluate

Run from inside the run folder, because the scripts read `data/` and write `models/` and `results/`
relative to it.

**Main run (224 px, 100 epochs), on any CUDA or MPS GPU:**

```bash
cd extra_imagenette/cluster_224
for k in srgb linear log; do python ../../src/train.py --kind $k --epochs 100; done
python ../../src/quantize.py     # FP32 + INT8 TorchScript models → models/
python ../../src/evaluate.py     # results/metrics.json, results/predictions.npz
python ../../src/plots.py        # charts + results/summary_table.md
```

**On a Slurm cluster** (three models in parallel):

```bash
bash hpc/setup_env.sh                    # once: PyTorch for CUDA 12.8 + OpenCV in ~/.local
cd extra_imagenette && mkdir -p models results
sbatch train_all.sbatch                  # writes models/*_fp32.pt and results/
```

`setup_env.sh` and `train_all.sbatch` use the module name (`anaconda3`), partition (`gpu`) and GPU type
(`h200`) of the cluster used here; adjust them for your cluster. Then copy `models/*_fp32.pt` into
`cluster_224/models/` and run `quantize.py`, `evaluate.py` and `plots.py` from `cluster_224/`.

**Second run (128 px, 30 epochs):**

```bash
cd extra_imagenette/laptop_128
./run_laptop.sh                  # whole pipeline, about 50 minutes on an M3 Pro
```

## Paper

The full paper, with background on the bi-illuminant dichromatic reflection model, related work and
discussion, is in [report/main.pdf](report/main.pdf). The LaTeX source, bibliography and figures are
in [report/](report/).

## References

1. B. A. Maxwell, S. Singhania, H. Fryling, H. Sun. *Log RGB images provide invariance to intensity
   and color balance variation for convolutional networks.* BMVC 2023.
2. B. A. Maxwell et al. *Logarithmic Lenses: Exploring log RGB data for image classification.*
   CVPR 2024.
3. B. A. Maxwell, R. M. Friedhoff, C. A. Smith. *A bi-illuminant dichromatic reflection model for
   understanding images.* CVPR 2008.
4. B. Jacob et al. *Quantization and training of neural networks for efficient
   integer-arithmetic-only inference.* CVPR 2018.
5. K. He, X. Zhang, S. Ren, J. Sun. *Deep residual learning for image recognition.* CVPR 2016.
6. J. Howard. *Imagenette.* https://github.com/fastai/imagenette, 2019.

## Author

**Akashdeep Gangatkar Madhusudhan**, Khoury College of Computer Sciences, Northeastern University,
Seattle

## Acknowledgements

Independent research project carried out in CS 5330 Computer Vision at Northeastern University,
working with **Prof. Bruce A. Maxwell**, whose log RGB research this project builds on and who
provided the log-conversion procedure used for the log inputs.
