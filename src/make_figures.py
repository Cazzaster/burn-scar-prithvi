"""README figures from data/cache/ (run src/compare.py first) -> docs/figures/.

  comparison.jpg       four methods side by side, coloured by agreement with the official perimeters
  unburned_islands.jpg before/after close-up: most "missed" area inside the perimeters did not burn
  fader.gif            before -> after -> final map, the web map's fader in a few seconds (README + LinkedIn)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
C = ROOT / "data/cache"
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

post = np.load(C / "post.npz")["stack"]; pre = np.load(C / "pre.npz")["stack"]
prob = np.load(C / "prob.npy"); dnbr = np.load(C / "dnbr.npy")
truth = np.load(C / "truth.npy"); hybrid = np.load(C / "hybrid.npy"); valid = np.load(C / "valid.npy")
metrics = json.loads((ROOT / "data/metrics_spike.json").read_text())
best_key = next(k for k in metrics if k.startswith("dnbr_best_"))
best_th = float(best_key.rsplit("_", 1)[1])

GOLD, MAG, CYAN = np.array([1, .78, .15]), np.array([.9, .2, .75]), np.array([.25, .85, .95])
METHODS = [("Prithvi + change check (final)", hybrid, "prithvi_change_checked"),
           ("Prithvi alone", (prob > 0.5) & valid, "prithvi"),
           ("dNBR > 0.10 (USGS standard)", (dnbr > 0.10) & valid, "dnbr_0.1"),
           (f"dNBR > {best_th:.2f} (best threshold, uses the answer key)", (dnbr > best_th) & valid, best_key)]


def rgb(stack, bands=(2, 1, 0), lo_hi=None):
    """Natural colour with one joint stretch; pass lo_hi to reuse another image's stretch."""
    im = np.stack([stack[b] for b in bands], -1)
    lo, hi = lo_hi or np.nanpercentile(im[::4, ::4], [1, 99.5])
    return np.nan_to_num(np.clip((im - lo) / (hi - lo), 0, 1) ** 0.85), (lo, hi)


def overlay(pred, base, a=0.75):
    im = base.copy()
    for m, c in ((pred & truth, GOLD), (pred & ~truth & valid, MAG), (~pred & truth & valid, CYAN)):
        im[m] = (1 - a) * im[m] + a * c
    return im


post_rgb, stretch = rgb(post)
pre_rgb, _ = rgb(pre, lo_hi=stretch)          # same stretch, so before and after compare like with like

# --- 1. comparison: 2 x 2 panels
fig, axes = plt.subplots(2, 2, figsize=(20, 10.6))
for ax, (name, pred, key) in zip(axes.flat, METHODS):
    s = metrics[key]
    ax.imshow(overlay(pred, post_rgb)[::2, ::2]); ax.axis("off")
    ax.set_title(f"{name}\nIoU {s['iou']:.3f} · precision {s['precision']:.3f} · recall {s['recall']:.3f}",
                 fontsize=13)
fig.legend(handles=[Patch(color=GOLD, label="Burned: method and official perimeter agree"),
                    Patch(color=MAG, label="Method only (false alarm)"),
                    Patch(color=CYAN, label="Official only (missed, or an unburned island)")],
           loc="lower center", ncol=3, fontsize=13, frameon=False)
fig.suptitle("Smokehouse Creek fire, Texas Panhandle: burned area after the fire (HLS, March 10-12, 2024) "
             "vs. official WFIGS perimeters", fontsize=15)
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.07, wspace=0.03, hspace=0.28)
fig.savefig(OUT / "comparison.jpg", dpi=100, pil_kwargs={"quality": 85}); plt.close(fig)

# --- 2. unburned islands: before / after in shortwave false colour, perimeter yellow, "missed" cyan
def swir(stack):
    im = np.stack([stack[5], stack[3], stack[2]], -1)     # SWIR2, NIR, red: fresh burn shows orange-red
    return np.nan_to_num(np.clip(im / 0.35, 0, 1))


r0, r1, c0, c1 = 908, 1408, 4425, 5125                     # north-east part of the Smokehouse Creek perimeter
miss = (truth & valid & ~hybrid)[r0:r1, c0:c1]
t = truth[r0:r1, c0:c1]
perim = t ^ ndimage.binary_erosion(t, iterations=2, border_value=1)
missed_edge = miss ^ ndimage.binary_erosion(miss, iterations=2, border_value=1)
before, after = swir(pre[:, r0:r1, c0:c1]), swir(post[:, r0:r1, c0:c1])
for im in (before, after):
    im[perim] = (1, 1, 0); im[missed_edge] = CYAN
fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
for ax, im, title in zip(axes, (before, after), ("Before the fire (Feb 2024)", "After the fire (Mar 2024)")):
    ax.imshow(im); ax.set_title(title, fontsize=14); ax.axis("off")
fig.legend(handles=[Patch(color=(1, 1, 0), label="Official perimeter"),
                    Patch(color=CYAN, label='Counted as "missed" by the final map')],
           loc="lower center", ncol=2, fontsize=13, frameon=False)
fig.suptitle("Shortwave false colour (fresh burn = orange-red): the outlined patches look the same before and "
             "after,\nso the fire skipped them. The perimeter is an outer boundary, not a burn map.", fontsize=13)
plt.tight_layout(rect=(0, 0.06, 1, 0.92))
fig.savefig(OUT / "unburned_islands.jpg", dpi=100, pil_kwargs={"quality": 85}); plt.close(fig)

# --- 3. fader GIF: before -> after -> final map
STEP = 9                                                    # 6241 px wide -> ~690 px
a_pre, a_post = pre_rgb[::STEP, ::STEP], post_rgb[::STEP, ::STEP]
a_final = overlay(hybrid, post_rgb)[::STEP, ::STEP]
font = ImageFont.load_default(size=22)
small = ImageFont.load_default(size=15)


def frame(im, label, sub=""):
    img = Image.fromarray((im * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, img.width, 38 if not sub else 60), fill=(20, 20, 20))
    d.text((12, 7), label, font=font, fill=(255, 255, 255))
    if sub:
        d.text((12, 36), sub, font=small, fill=(200, 200, 200))
    return img


f = metrics["prithvi_change_checked"]
frames, durations = [], []
def add(im, label, sub, ms):
    frames.append(frame(im, label, sub)); durations.append(ms)

add(a_pre, "Before: Feb 2024", "Texas Panhandle, NASA HLS 30 m", 1400)
for k in range(1, 5):
    w = k / 5
    add((1 - w) * a_pre + w * a_post, "Before -> after", "", 140)
add(a_post, "After: Mar 10-12, 2024", "Smokehouse Creek fire, ~1.24M acres burned", 1400)
for k in range(1, 5):
    w = k / 5
    add((1 - w) * a_post + w * a_final, "Prithvi + change check", "", 140)
add(a_final, f"Prithvi + change check: IoU {f['iou']:.3f}",
    f"gold = agrees with official perimeter · magenta = extra · cyan = missed", 2600)
pal = [fr.convert("P", palette=Image.ADAPTIVE, colors=128) for fr in frames]
pal[0].save(OUT / "fader.gif", save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)

for p in sorted(OUT.iterdir()):
    print(f"{p.name:22s} {p.stat().st_size / 1e6:5.2f} MB")
