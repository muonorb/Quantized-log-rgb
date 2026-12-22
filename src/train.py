# Step 2: train ResNet18 from scratch on one input type.
# Usage: python src/train.py --kind log --epochs 30

import json
import time
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import KINDS, SETTINGS, LinearImages, build_model, class_names, to_input

parser = argparse.ArgumentParser()
parser.add_argument("--kind", choices=KINDS, required=True)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch", type=int, default=32)
args = parser.parse_args()

torch.manual_seed(0)
if torch.cuda.is_available():          # HPC (NVIDIA GPU)
    device, workers = "cuda", 8
    torch.backends.cudnn.benchmark = True
elif torch.backends.mps.is_available():  # Mac GPU
    device, workers = "mps", 0
else:
    device, workers = "cpu", 0
print("device:", device)

loader_args = dict(num_workers=workers, pin_memory=(device == "cuda"), persistent_workers=workers > 0)
train_loader = DataLoader(LinearImages("train", train=True), batch_size=args.batch, shuffle=True, **loader_args)
val_loader = DataLoader(LinearImages("val"), batch_size=64, **loader_args)
if len(val_loader.dataset) == 0:  # tiny sample data has no val images
    val_loader = DataLoader(LinearImages("train"), batch_size=64)

model = build_model(len(class_names())).to(device)

# Optimizer and scheduler chosen per input type (Option A)
cfg = SETTINGS[args.kind]
if cfg["opt"] == "adam":
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=cfg["eps"], weight_decay=cfg["wd"])
else:
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["wd"])
if cfg["sched"] == "poly":
    sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=args.epochs, power=1)
else:
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.8)
loss_fn = nn.CrossEntropyLoss()


def evaluate(loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = to_input(x.to(device), args.kind), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


history, best = [], -1
for epoch in range(args.epochs):
    model.train()
    t0, loss_sum, correct, total = time.time(), 0.0, 0, 0
    for x, y in train_loader:
        x, y = to_input(x.to(device), args.kind), y.to(device)
        out = model(x)
        loss = loss_fn(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_sum += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    sched.step()

    val_acc = evaluate(val_loader)
    history.append(dict(epoch=epoch + 1, loss=loss_sum / total, train_acc=correct / total,
                        val_acc=val_acc, seconds=time.time() - t0))
    print(f"[{args.kind}] epoch {epoch + 1}/{args.epochs}  loss {loss_sum / total:.3f}  "
          f"train {correct / total:.3f}  val {val_acc:.3f}  ({time.time() - t0:.0f}s)")

    # Keep the model with the best validation accuracy
    if val_acc > best:
        best = val_acc
        torch.save(model.state_dict(), f"models/{args.kind}_fp32.pt")
    json.dump(history, open(f"results/history_{args.kind}.json", "w"), indent=1)

print(f"best val acc {best:.3f}")
