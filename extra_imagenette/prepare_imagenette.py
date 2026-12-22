# Backup dataset: Imagenette JPGs -> pseudo-linear 256x256 images + labels + split.
# Pseudo-linear = 8-bit sRGB JPG with the sRGB curve undone (Logarithmic Lenses, Sec. 4.3).
# Output has the same format as the RAW10 pipeline, so the main scripts in ../src work unchanged.
# Usage (from this folder): python prepare_imagenette.py

import os
import glob
from multiprocessing import Pool

import cv2
import numpy as np

SRC = "imagenette2-320"
OUT = "data/processed"
SIZE = 256
CLASSES = {"n01440764": "tench", "n02102040": "springer", "n02979186": "cassette_player",
           "n03000684": "chain_saw", "n03028079": "church", "n03394916": "french_horn",
           "n03417042": "garbage_truck", "n03425413": "gas_pump", "n03445777": "golf_ball",
           "n03888257": "parachute"}


def load_pseudo_linear(path):
    """Read one JPG, undo the sRGB curve, resize in linear space, center crop."""
    srgb = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    h, w = lin.shape[:2]
    s = SIZE / min(h, w)
    lin = cv2.resize(lin, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    h, w = lin.shape[:2]
    y, x = (h - SIZE) // 2, (w - SIZE) // 2
    return np.round(lin[y:y + SIZE, x:x + SIZE] * 65535).astype(np.uint16)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    wnids = sorted(CLASSES)
    files, labels, splits = [], [], []

    # Official train folder -> 90% train / 10% dev (per class); official val folder -> test
    for c, wnid in enumerate(wnids):
        train = rng.permutation(sorted(glob.glob(f"{SRC}/train/{wnid}/*.JPEG")))
        n_dev = round(0.1 * len(train))
        test = sorted(glob.glob(f"{SRC}/val/{wnid}/*.JPEG"))
        for group, code in [(train[n_dev:], 0), (train[:n_dev], 1), (test, 2)]:
            files += list(group)
            labels += [c] * len(group)
            splits += [code] * len(group)

    with Pool() as pool:
        images = pool.map(load_pseudo_linear, files, chunksize=32)

    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/linear.npy", np.stack(images))
    np.save(f"{OUT}/labels.npy", np.array(labels))
    np.save(f"{OUT}/splits.npy", np.array(splits, np.int8))
    open(f"{OUT}/classes.txt", "w").write("\n".join(CLASSES[w] for w in wnids))
    open(f"{OUT}/files.txt", "w").write("\n".join(os.path.basename(f) for f in files))

    splits = np.array(splits)
    print(f"saved {len(files)} images, classes: {[CLASSES[w] for w in wnids]}")
    print("train/dev/test:", [int((splits == k).sum()) for k in range(3)])
