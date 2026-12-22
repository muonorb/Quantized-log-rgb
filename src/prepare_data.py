# Step 1: RAW10 linear TIFFs -> 256x256 linear images + labels + split.
# Uses the dataset's own trainset / devset / testset folders; label = class folder name.
# Usage: python src/prepare_data.py "data/RAW10 Dataset/.../lin640"

import os
import sys
import glob
from multiprocessing import Pool

import cv2
import numpy as np

SIZE = 256
OUT = "data/processed"
SPLITS = {"trainset": 0, "devset": 1, "testset": 2}


def load_linear(path):
    """Read one 16-bit linear TIFF, resize in linear space, center crop to SIZE x SIZE."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)      # keep full 16-bit values
    if img is None or img.dtype != np.uint16:
        print("skip", os.path.basename(path))
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Resize is the only change: short edge -> SIZE (in linear), then center crop
    h, w = img.shape[:2]
    s = SIZE / min(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    y, x = (h - SIZE) // 2, (w - SIZE) // 2
    return np.round(img[y:y + SIZE, x:x + SIZE]).astype(np.uint16)


if __name__ == "__main__":
    root = sys.argv[1]
    files, names, splits = [], [], []
    for split, code in SPLITS.items():
        for f in sorted(glob.glob(os.path.join(root, split, "*", "*.tif*"))):
            files.append(f)
            names.append(os.path.basename(os.path.dirname(f)).lower())
            splits.append(code)
    print(f"{len(files)} TIFF files found")

    with Pool() as pool:
        images = pool.map(load_linear, files, chunksize=16)

    keep = [i for i, im in enumerate(images) if im is not None]
    classes = sorted(set(names))
    labels = np.array([classes.index(names[i]) for i in keep])
    splits = np.array([splits[i] for i in keep], np.int8)

    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/linear.npy", np.stack([images[i] for i in keep]))
    np.save(f"{OUT}/labels.npy", labels)
    np.save(f"{OUT}/splits.npy", splits)
    open(f"{OUT}/classes.txt", "w").write("\n".join(classes))
    open(f"{OUT}/files.txt", "w").write("\n".join(os.path.basename(files[i]) for i in keep))

    print(f"saved {len(keep)} images, {len(classes)} classes: {classes}")
    print("train/dev/test:", [int((splits == k).sum()) for k in range(3)])
