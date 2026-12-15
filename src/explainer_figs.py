"""Panels for the explainer video (video-creator/build_geo_explainers.py burnscar), from data/cache/.
Run src/compare.py first. Writes docs/explainer/*.jpg plus facts.json (numbers the narration quotes)."""
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rasterio.features import rasterize
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
C = ROOT / "data/cache"
OUT = ROOT / "docs/explainer"
OUT.mkdir(parents=True, exist_ok=True)
CRS = "EPSG:32614"

post = np.load(C / "post.npz")["stack"]; pre = np.load(C / "pre.npz")["stack"]
prob = np.load(C / "prob.npy"); dnbr = np.load(C / "dnbr.npy")
truth = np.load(C / "truth.npy"); hybrid = np.load(C / "hybrid.npy")
valid = np.load(C / "valid.npy")    # data, cloud-free, not open water (compare.py)
alone = (prob > 0.5) & valid
dropped = alone & ~hybrid
ac = 30 * 30 / 4046.86

# same grid as compare.py
from rasterio.transform import from_origin
fires = gpd.read_file(ROOT / "data/reference/wfigs_area_feb_mar_2024.geojson").to_crs(CRS)
x0, y0, x1, y1 = fires.total_bounds
x0, y0, x1, y1 = (np.floor((x0 - 3000) / 30) * 30, np.floor((y0 - 3000) / 30) * 30,
                  np.ceil((x1 + 3000) / 30) * 30, np.ceil((y1 + 3000) / 30) * 30)
T = from_origin(x0, y1, 30, 30)
H, W = truth.shape
edge = rasterize(((g.boundary.buffer(45), 1) for g in fires.geometry), out_shape=(H, W), transform=T).astype(bool)


def rgb(stack, bands=(2, 1, 0), joint=True):
    """joint=True: one stretch for all bands (keeps natural colour); False: per band (false colour)."""
    im = np.stack([stack[b] for b in bands], -1)
    ax = None if joint else (0, 1)
    lo = np.nanpercentile(im[::4, ::4], 1, axis=ax); hi = np.nanpercentile(im[::4, ::4], 99.5, axis=ax)
    im = np.clip((im - lo) / (hi - lo), 0, 1) ** 0.85
    return np.nan_to_num(im)


BASE = rgb(post)
lo_pre = None
GOLD, MAG, CYAN = np.array([1, .78, .15]), np.array([.9, .2, .75]), np.array([.25, .85, .95])


def overlay(pred, base=BASE, a=0.75):
    im = base.copy()
    for m, c in ((pred & truth, GOLD), (pred & ~truth & valid, MAG), (~pred & truth & valid, CYAN)):
        im[m] = (1 - a) * im[m] + a * c
    return im


def save(name, im, win=None, step=3):
    if win:
        r0, r1, c0, c1 = win
        im = im[r0:r1, c0:c1]; step = 1
    im = im[::step, ::step]
    if im.dtype != np.uint8:
        im = (np.clip(im, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(im).save(OUT / f"{name}.jpg", quality=90)


def win_around(mask, aspect=1.3, pad=1.15, min_h=500):
    r, c = np.where(mask)
    rc, cc = (r.min() + r.max()) / 2, (c.min() + c.max()) / 2
    h = max((r.max() - r.min()) * pad, (c.max() - c.min()) * pad / aspect, min_h); w = h * aspect
    r0 = int(np.clip(rc - h / 2, 0, H - h)); c0 = int(np.clip(cc - w / 2, 0, W - w))
    return r0, int(r0 + h), c0, int(c0 + w)


# 1. post-fire true colour with official perimeters
p = BASE.copy(); p[edge] = 1.0
save("post_perimeters", p)
save("post_true", BASE)
# 2. pre vs post zoom at the fire's west edge (a burn boundary)
lab_t, _ = ndimage.label(truth)
sm = fires[fires.poly_IncidentName == "Smokehouse Creek"].geometry.iloc[0]
cx = (sm.bounds[0] - x0) / 30 + 0.42 * (sm.bounds[2] - sm.bounds[0]) / 30
cy = (y1 - sm.centroid.y) / 30
zw = (int(cy - 420), int(cy + 420), int(cx - 300), int(cx + 300))
pre_rgb = rgb(pre)
save("zoom_pre", pre_rgb, zw); save("zoom_post", BASE, zw)
save("pre_true", pre_rgb)
# 3. shortwave false colour (SWIR2, NIR, red): fresh scars go dark
save("post_swir", rgb(post, (5, 3, 2), joint=False))
# 4. model probability
cm = plt.get_cmap("inferno")
save("prob", np.nan_to_num(cm(np.nan_to_num(prob))[..., :3]))
# 5. dNBR, diverging
d = np.clip(np.nan_to_num(dnbr, nan=0, posinf=0, neginf=0), -0.3, 0.3)
save("dnbr", plt.get_cmap("BrBG_r")((d + 0.3) / 0.6)[..., :3])
# 6. method overlays
save("answer_key", overlay(truth))
save("dnbr_010", overlay((dnbr > 0.10) & valid))
save("prithvi_alone", overlay(alone))
save("final", overlay(hybrid))
# 7. zoom on the biggest cluster of dropped patches
lab, n = ndimage.label(dropped, structure=np.ones((3, 3)))
sizes = ndimage.sum(dropped, lab, np.arange(1, n + 1))
big = lab == (np.argmax(sizes) + 1)
zd = win_around(big)
save("dropped_true", BASE, zd); save("dropped_alone", overlay(alone), zd); save("dropped_final", overlay(hybrid), zd)
# 8. Grape Vine Creek: dNBR vs final
gv = rasterize([(fires[fires.poly_IncidentName == "Grape Vine Creek"].geometry.iloc[0], 1)],
               out_shape=(H, W), transform=T).astype(bool)
zg = win_around(gv, aspect=2.0, pad=1.2, min_h=150)
save("grape_true", BASE, zg); save("grape_dnbr", overlay((dnbr > 0.10) & valid), zg); save("grape_final", overlay(hybrid), zg)

# medians per patch (kept vs dropped), for the narration
lab_a, na = ndimage.label(alone, structure=np.ones((3, 3)))
med = ndimage.median(np.nan_to_num(dnbr), lab_a, np.arange(1, na + 1))
facts = dict(grid=[H, W], pixels=int(H * W), dropped_acres=round(float(dropped.sum() * ac)),
             n_patches=int(na), n_dropped=int((med <= 0).sum()),
             dropped_pixel_median=round(float(np.median(dnbr[dropped])), 3),
             kept_pixel_median=round(float(np.median(dnbr[hybrid])), 3),
             unburned_median=round(float(np.nanmedian(dnbr[valid & ~truth & np.isfinite(dnbr)])), 3),
             burned_median=round(float(np.nanmedian(dnbr[valid & truth & np.isfinite(dnbr)])), 3),
             windows=dict(zoom=zw, dropped=zd, grape=zg))
(OUT / "facts.json").write_text(json.dumps(facts, indent=1))
print(json.dumps(facts, indent=1))
