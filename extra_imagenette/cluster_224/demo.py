# Live demo: change the light on a test photo and watch the three 8-bit models answer.
# Usage (from this folder): ../../.venv/bin/python demo.py
# Click a thumbnail (or press 0-9) to pick a photo, drag the Light and Color sliders.
# Keys: N = random photo, F = random dim-light win for log, Q = quit.

import sys
import warnings

import cv2
import numpy as np
import torch

sys.path.insert(0, "../../src")
from common import LinearImages, class_names, relight, to_input

warnings.filterwarnings("ignore")
torch.backends.quantized.engine = "qnnpack"

KINDS = [("srgb", "sRGB"), ("linear", "Linear"), ("log", "Log")]
models = {k: torch.jit.load(f"models/{k}_int8.ts").eval() for k, _ in KINDS}
names = class_names()
test = LinearImages("test")
rng = np.random.default_rng()

# One photo per class where, at x0.25 light, 8-bit sRGB is wrong and 8-bit log is right
GALLERY = [1, 389, 807, 1142, 1545, 1934, 2340, 2739, 3136, 3536]
THUMB, GAP, TOP = 114, 12, 650
idx = GALLERY[0]          # start on the fish, normal light

# All dim-light wins for log (for the F key)
P = np.load("results/predictions.npz")
y = P["labels"]
flips = np.where((P["srgb_int8/bright_x0.25"] != y) & (P["log_int8/bright_x0.25"] == y))[0]


def thumb(i):
    """Small sRGB picture of a test photo in normal light."""
    v = to_input(test[i][0].unsqueeze(0), "srgb")[0].permute(1, 2, 0).numpy()
    v = cv2.cvtColor((v * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return cv2.resize(v, (THUMB, THUMB), interpolation=cv2.INTER_AREA)


thumbs = [thumb(i) for i in GALLERY]


def pick(i):
    """Show photo i at a quarter of the light."""
    global idx
    idx = i
    cv2.setTrackbarPos("Light", WIN, 0)    # x0.25
    cv2.setTrackbarPos("Color", WIN, 50)


def on_mouse(event, mx, my, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and TOP <= my <= TOP + THUMB:
        n = (mx - 30) // (THUMB + GAP)
        if 0 <= n < len(GALLERY) and (mx - 30) % (THUMB + GAP) < THUMB:
            pick(GALLERY[n])


WIN = "Log RGB under 8-bit quantization (click a photo or 0-9, N = random, F = dim-light win, Q = quit)"
cv2.namedWindow(WIN)
cv2.createTrackbar("Light", WIN, 50, 100, lambda v: None)   # 50 = normal light
cv2.createTrackbar("Color", WIN, 50, 100, lambda v: None)   # 50 = no tint
cv2.setMouseCallback(WIN, on_mouse)

while True:
    img, label = test[idx]
    light = 2 ** ((cv2.getTrackbarPos("Light", WIN) - 50) / 25)   # x0.25 .. x4
    shift = (cv2.getTrackbarPos("Color", WIN) - 50) / 100          # -0.5 (bluer) .. +0.5 (warmer)
    lin = relight(img.unsqueeze(0), (light * (1 + shift), light, light * (1 - shift)))

    canvas = np.full((800, 1320, 3), (242, 246, 247), np.uint8)
    for i, (k, title) in enumerate(KINDS):
        x = to_input(lin, k)
        with torch.no_grad():
            prob = torch.softmax(models[k](x), 1)[0]
        pred = int(prob.argmax())

        # Picture of what this model sees (log scaled to 0-1 for display)
        view = x[0].permute(1, 2, 0).numpy()
        if k == "log":
            view = view / np.log(255)
        view = cv2.cvtColor((np.clip(view, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        x0 = 30 + i * 430
        canvas[70:470, x0:x0 + 400] = cv2.resize(view, (400, 400), interpolation=cv2.INTER_NEAREST)

        # Title and prediction: green if right, red if wrong
        ok = pred == label
        color = (60, 140, 40) if ok else (40, 40, 200)
        cv2.putText(canvas, f"{title} (8-bit)", (x0, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (61, 33, 20), 2)
        cv2.putText(canvas, names[pred].replace("_", " "), (x0, 520), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(canvas, f"{100 * prob[pred]:.0f}% sure  {'RIGHT' if ok else 'WRONG'}", (x0, 560),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(canvas, f"True class: {names[label].replace('_', ' ')}    Light x{light:.2f}    Color {shift:+.2f}",
                (30, 610), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 70, 60), 2)

    # Gallery: click a photo (or press its number) to show it at a quarter of the light
    for n, t in enumerate(thumbs):
        tx = 30 + n * (THUMB + GAP)
        canvas[TOP:TOP + THUMB, tx:tx + THUMB] = t
        if GALLERY[n] == idx:
            cv2.rectangle(canvas, (tx - 4, TOP - 4), (tx + THUMB + 3, TOP + THUMB + 3), (122, 138, 31), 4)
        cv2.rectangle(canvas, (tx, TOP), (tx + 26, TOP + 30), (61, 33, 20), -1)
        cv2.putText(canvas, str(n), (tx + 6, TOP + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, "Click a photo or press 0-9", (30, TOP + THUMB + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (80, 70, 60), 1)
    cv2.imshow(WIN, canvas)

    key = cv2.waitKey(30) & 0xFF
    if key in (ord("q"), 27):
        break
    if ord("0") <= key <= ord("9"):
        pick(GALLERY[key - ord("0")])
    if key == ord("n"):
        idx = int(rng.integers(len(test)))
    if key == ord("f"):
        pick(int(rng.choice(flips)))

cv2.destroyAllWindows()
