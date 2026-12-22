# Shared helpers: image conversions, dataset, model, and training settings.

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.models.quantization import resnet18

DATA_DIR = "data/processed"
KINDS = ["srgb", "linear", "log"]
# Optional low-resolution mode for the laptop, e.g. RESIZE=144 CROP=128.
# Not set = original setup (256 px stored images, 224 px crops).
CROP = int(os.environ.get("CROP", 224))
RESIZE = int(os.environ.get("RESIZE", 0))

# Per-input optimizer settings from Logarithmic Lenses, Table 4 (ResNet18)
SETTINGS = {
    "srgb":   dict(opt="sgd",  lr=0.0005,  momentum=0.9, wd=0.01, sched="step"),
    "linear": dict(opt="sgd",  lr=0.0045,  momentum=0.9, wd=0.01, sched="step"),
    "log":    dict(opt="adam", lr=0.00736, eps=0.1,      wd=0.01, sched="poly"),
}


def to_input(lin, kind):
    """Convert a linear image tensor in [0, 1] (16-bit / 65535) to the network's input space."""
    v8 = torch.floor(lin * 65535 / 256)          # integer divide 16-bit -> [0, 255]
    if kind == "linear":
        return v8 / 255
    if kind == "srgb":
        # Standard sRGB curve, then rounded to 8 bits like a JPEG
        s = torch.where(lin <= 0.0031308, 12.92 * lin,
                        1.055 * lin.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)
        return torch.round(s * 255) / 255
    if kind == "log":
        # Professor's recipe: clip to [1, 255], then natural log. Range [0, 5.54]
        return torch.log(v8.clamp(1, 255))
    raise ValueError(kind)


def relight(lin, gains):
    """Change the lighting in linear space: multiply each channel, then clip (sensor saturation)."""
    g = torch.tensor(gains, dtype=lin.dtype).view(1, 3, 1, 1)
    return (lin * g).clamp(0, 1)


def load_split(split):
    """Return (images uint16 N x 256 x 256 x 3, labels) for 'train', 'val' or 'test'."""
    images = np.load(f"{DATA_DIR}/linear.npy", mmap_mode="r")
    labels = np.load(f"{DATA_DIR}/labels.npy")
    splits = np.load(f"{DATA_DIR}/splits.npy")
    idx = np.where(splits == {"train": 0, "val": 1, "test": 2}[split])[0]
    return images, labels, idx


def class_names():
    return open(f"{DATA_DIR}/classes.txt").read().split()


class LinearImages(Dataset):
    """Serves linear images as float tensors in [0, 1]. Conversion to sRGB/log happens later."""

    def __init__(self, split, train=False):
        self.images, self.labels, self.idx = load_split(split)
        self.train = train
        if RESIZE:
            # Low-res mode: resize this split once (in linear space) and keep it in RAM
            self.images = np.stack([cv2.resize(np.asarray(self.images[j]), (RESIZE, RESIZE),
                                               interpolation=cv2.INTER_AREA) for j in self.idx])
            self.labels = self.labels[self.idx]
            self.idx = np.arange(len(self.idx))

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        img = torch.from_numpy(self.images[j].astype(np.float32) / 65535).permute(2, 0, 1)
        size = img.shape[1]
        if self.train:
            # Random crop + flip, done in linear space
            y, x = np.random.randint(0, size - CROP + 1, 2)
            img = img[:, y:y + CROP, x:x + CROP]
            if np.random.rand() < 0.5:
                img = img.flip(2)
        else:
            o = (size - CROP) // 2
            img = img[:, o:o + CROP, o:o + CROP]
        return img, int(self.labels[j])


def build_model(num_classes):
    """torchvision's quantizable ResNet18, random init (trained from scratch)."""
    return resnet18(weights=None, quantize=False, num_classes=num_classes)
