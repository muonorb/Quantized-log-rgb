#!/bin/bash
# Laptop backup run: Imagenette at 128 px, 30 epochs, same settings for all 3 inputs.
# Usage (from this folder): ./run_laptop.sh
set -e
export CROP=128 RESIZE=144
PY=../../.venv/bin/python
for k in srgb linear log; do $PY ../../src/train.py --kind $k --epochs 30 | tee results/train_$k.log; done
$PY ../../src/quantize.py
$PY ../../src/evaluate.py
$PY ../../src/plots.py
