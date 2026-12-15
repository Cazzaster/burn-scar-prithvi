"""Builds notebooks/burn_scar_prithvi.ipynb (no outputs). Run it, then execute the notebook to save outputs.
The notebook is self-contained (no import from src/) so it reads top to bottom and runs in Colab as is."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Mapping a million-acre wildfire with an AI foundation model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cazzaster/burn-scar-prithvi/blob/main/notebooks/burn_scar_prithvi.ipynb)

The **Smokehouse Creek Fire** (February 2024) burned more than a million acres of the Texas Panhandle, the largest
wildfire in Texas history. This notebook maps its burn scar from free satellite imagery three ways and scores each
against the official fire perimeters:

1. **Prithvi-EO-2.0** (NASA/IBM geospatial foundation model, fine-tuned for burn scars) on one post-fire image
2. **dNBR**, the classic before/after burn index, at the standard USGS threshold
3. **Prithvi + a change check**: keep a patch the model calls burned only if the ground actually got darker

| Method | IoU | Precision | Recall |
|---|---|---|---|
| **Prithvi + change check** | **0.94** | 0.96 | 0.97 |
| Prithvi alone | 0.83 | 0.85 | 0.97 |
| dNBR > 0.10 (USGS standard) | 0.55 | 0.98 | 0.55 |
| dNBR, best threshold picked with the answer key | 0.77 | 0.91 | 0.83 |

**Runtime:** about 15-20 minutes on a free Colab GPU (*Runtime → Change runtime type → T4 GPU*), most of it reading
imagery. No accounts or keys needed. Everything runs on open data and an open model.
""")

md("## 1. Setup")
code("""
# Colab: install the model library without replacing Colab's own torch / pandas builds.
import sys
if "google.colab" in sys.modules:
    from importlib.metadata import version
    pins = "\\n".join(f"{p}=={version(p)}" for p in ("torch", "torchvision", "pandas"))
    open("/content/pins.txt", "w").write(pins)
    !pip install -q terratorch==1.2.11 torchgeo==0.8.1 pystac-client planetary-computer rioxarray -c /content/pins.txt
""")
code("""
import time
import warnings
from datetime import datetime, timezone

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import requests
import rioxarray as rxr
import torch
import yaml
from affine import Affine
from huggingface_hub import hf_hub_download
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from scipy import ndimage

warnings.filterwarnings("ignore", category=RuntimeWarning)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", DEVICE, "| torch", torch.__version__)
if DEVICE == "cpu":
    print("No GPU: the model step will take much longer. In Colab: Runtime → Change runtime type → T4 GPU.")
""")

md("""
## 2. Study area and the answer key

One fixed grid for everything: 30 m pixels in UTM zone 14N, 6,241 × 2,713 pixels (about 17 million), covering the fire
plus a 3 km margin. Every method is scored on exactly these pixels.

The answer key is every **official wildfire perimeter** in the area that burned before the post-fire image, from the
NIFC WFIGS Interagency Perimeters service (public domain). The fire dates are filtered here rather than in the query.
""")
code("""
CRS, RES = "EPSG:32614", 30
X0, Y0, X1, Y1 = 235470, 3913110, 422700, 3994500
W, H = (X1 - X0) // RES, (Y1 - Y0) // RES
TRANSFORM = Affine(RES, 0, X0, 0, -RES, Y1)
BBOX_WGS84 = transform_bounds(CRS, "EPSG:4326", X0, Y0, X1, Y1)
ACRES_PER_PX = RES * RES / 4046.86
print(f"grid {W} x {H} = {W * H / 1e6:.1f} M pixels")

WFIGS = ("https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
         "WFIGS_Interagency_Perimeters/FeatureServer/0/query")
r = requests.get(WFIGS, timeout=120, params=dict(
    where="1=1", geometry=",".join(map(str, BBOX_WGS84)), geometryType="esriGeometryEnvelope", inSR=4326,
    spatialRel="esriSpatialRelIntersects", outSR=4326, f="geojson",
    outFields="poly_IncidentName,poly_GISAcres,attr_FireDiscoveryDateTime,attr_IncidentTypeCategory"))
r.raise_for_status()
fires = gpd.GeoDataFrame.from_features(r.json()["features"], crs=4326)
found = pd.to_datetime(fires.attr_FireDiscoveryDateTime, unit="ms", utc=True)
fires = fires[(fires.attr_IncidentTypeCategory == "WF") &
              (found >= datetime(2024, 2, 1, tzinfo=timezone.utc)) &
              (found <= datetime(2024, 3, 12, tzinfo=timezone.utc))]
fires = fires.sort_values("poly_GISAcres", ascending=False).to_crs(CRS).reset_index(drop=True)
truth = rasterize(((g, 1) for g in fires.geometry), out_shape=(H, W), transform=TRANSFORM).astype(bool)
print(fires[["poly_IncidentName", "poly_GISAcres"]].round(0).to_string(index=False))
print(f"official burned area on the grid: {truth.sum() * ACRES_PER_PX:,.0f} acres")
""")

md("""
## 3. Satellite imagery: NASA HLS

**Harmonized Landsat and Sentinel-2 (HLS)** combines Landsat 8/9 and Sentinel-2 A/B on a common 30 m grid with matched
reflectance, so together they see the same spot every 2-3 days. We read it from the Microsoft Planetary Computer STAC
catalog. The files are cloud-optimized GeoTIFFs, so only the blocks covering our area are downloaded.

Six bands, the ones Prithvi was trained on: blue, green, red, near infrared (NIR), and two shortwave infrared (SWIR).

- **Clouds:** the HLS `Fmask` layer flags cloud, cloud-adjacent and cloud-shadow pixels (bits 1-3); those are dropped.
- **Mosaicking:** scenes are listed in priority order; later ones only fill pixels that are still empty.
- **Lesson learned:** a scene the catalog lists as "0% cloud" can still be mostly empty because the area sits at the
  edge of the satellite's path. The first pre-fire mosaic covered only 68% of the grid, so backup dates are listed.
""")
code("""
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
ASSETS = {"S30": dict(blue="B02", green="B03", red="B04", nir="B8A", swir1="B11", swir2="B12"),   # Sentinel-2
          "L30": dict(blue="B02", green="B03", red="B04", nir="B05", swir1="B06", swir2="B07")}   # Landsat
FMASK_BAD = 0b1110  # bits 1-3: cloud, adjacent to cloud/shadow, cloud shadow

# (sensor, date) in priority order. Fire started 2024-02-26.
POST = [("S30", "2024-03-12"), ("S30", "2024-03-10"), ("L30", "2024-03-11"), ("L30", "2024-03-10")]
PRE = [("S30", "2024-02-24"), ("L30", "2024-02-25"), ("S30", "2024-02-19"), ("L30", "2024-02-08")]
catalog = pystac_client.Client.open(STAC, modifier=pc.sign_inplace)


def read_to_grid(href, resampling, nodata):
    da = rxr.open_rasterio(href).squeeze(drop=True)
    b = transform_bounds(CRS, da.rio.crs, X0, Y0, X1, Y1)
    try:  # clip in the source CRS first so only the needed blocks are read
        da = da.rio.clip_box(b[0] - 300, b[1] - 300, b[2] + 300, b[3] + 300)
    except Exception:
        return None  # scene does not overlap the grid
    da = da.rio.write_nodata(nodata)
    return da.rio.reproject(CRS, transform=TRANSFORM, shape=(H, W), resampling=resampling, nodata=nodata).values


def load_mosaic(specs):
    stack = np.full((6, H, W), np.nan, "float32")
    for sensor, date in specs:
        items = catalog.search(collections=[f"hls2-{sensor.lower()}"], bbox=BBOX_WGS84, datetime=date).item_collection()
        for item in items:
            fm = read_to_grid(item.assets["Fmask"].href, Resampling.nearest, 255)
            if fm is None:
                continue
            fill = (fm != 255) & ((fm.astype("uint8") & FMASK_BAD) == 0) & np.isnan(stack[0])
            if not fill.any():
                continue
            for b, name in enumerate(BANDS):
                v = read_to_grid(item.assets[ASSETS[sensor][name]].href, Resampling.bilinear, -9999)
                ok = fill & (v > -9999)
                stack[b][ok] = v[ok] * 0.0001  # HLS scale factor -> reflectance 0-1
            print(f"  {item.id}: +{fill.mean():.1%}")
    print(f"  coverage {np.isfinite(stack[0]).mean():.1%}")
    return stack


t = time.time(); print("post-fire"); post = load_mosaic(POST)
print("pre-fire"); pre = load_mosaic(PRE); print(f"{(time.time() - t) / 60:.1f} min")
""")
code("""
def rgb(stack, lo_hi=None):
    im = np.stack([stack[2], stack[1], stack[0]], -1)
    lo, hi = lo_hi or np.nanpercentile(im[::4, ::4], [1, 99.5])
    return np.nan_to_num(np.clip((im - lo) / (hi - lo), 0, 1) ** 0.85), (lo, hi)

post_rgb, stretch = rgb(post)
pre_rgb, _ = rgb(pre, stretch)  # same stretch so the two compare fairly
fig, ax = plt.subplots(2, 1, figsize=(14, 12))
for a, im, title in zip(ax, (pre_rgb, post_rgb),
                        ("Before: Feb 8-25, 2024", "After: Mar 10-12, 2024, with the official perimeters")):
    a.imshow(im, extent=(X0, X1, Y0, Y1)); a.set_title(title); a.axis("off")
fires.boundary.plot(ax=ax[1], color="white", linewidth=0.6)
plt.tight_layout(); plt.show()
""")

md("""
## 4. The AI model: Prithvi-EO-2.0 burn scars

[Prithvi-EO-2.0-300M-BurnScars](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars) is NASA and
IBM's 300-million-parameter Earth-observation foundation model, fine-tuned on labeled US burn scars (Apache-2.0). It
takes the six HLS bands of **one** image and returns, per pixel, the probability that the ground is burned.

Inference details that matter on a scene this size:
- **512-pixel tiles with 50% overlap**, blended with a Hann window so tile edges don't show.
- **Test-time augmentation:** each tile is also run flipped (4 ways) and the answers averaged. Without the overlap and
  flips, some fully burned tiles came back as square "unburned" holes.
""")
code("""
from terratorch.tasks import SemanticSegmentationTask

REPO = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars"
cfg = yaml.safe_load(open(hf_hub_download(REPO, "burn_scars_config.yaml")))
args = cfg["model"]["init_args"]
task = SemanticSegmentationTask(model_factory=args["model_factory"],
                                model_args=dict(args["model_args"], backbone_pretrained=False),
                                loss=args["loss"], ignore_index=args["ignore_index"])
ckpt = torch.load(hf_hub_download(REPO, "Prithvi_EO_V2_300M_BurnScars.pt"), map_location="cpu", weights_only=False)
missing, _ = task.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
assert not missing, f"weights missing from checkpoint: {missing[:3]}"
model = task.model.eval().to(DEVICE)
MEANS = np.array(cfg["data"]["init_args"]["means"], "float32")[:, None, None]
STDS = np.array(cfg["data"]["init_args"]["stds"], "float32")[:, None, None]
print(f"model loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M parameters on {DEVICE}")
""")
code("""
@torch.no_grad()
def predict_tile(chip):
    x = torch.from_numpy(np.nan_to_num((chip - MEANS) / STDS)[None].astype("float32")).to(DEVICE)
    out = 0
    for dims in ([], [-1], [-2], [-2, -1]):  # flip test-time augmentation
        xf = torch.flip(x, dims) if dims else x
        p = torch.softmax(model(xf).output, dim=1)[:, 1:2]
        out = out + (torch.flip(p, dims) if dims else p)
    return (out / 4)[0, 0].float().cpu().numpy()


def predict_scene(stack, size=512, step=256):
    prob = np.zeros((H, W), "float32"); wsum = np.zeros((H, W), "float32")
    win = np.outer(np.hanning(size), np.hanning(size)).astype("float32") + 1e-3
    ys = sorted(set(range(0, H - size + 1, step)) | {H - size})
    xs = sorted(set(range(0, W - size + 1, step)) | {W - size})
    for i, y in enumerate(ys):
        for x in xs:
            chip = stack[:, y:y + size, x:x + size]
            if np.isnan(chip).all():
                continue
            prob[y:y + size, x:x + size] += predict_tile(chip) * win
            wsum[y:y + size, x:x + size] += win
        print(f"\\r  row {i + 1}/{len(ys)}", end="")
    prob = np.where(wsum > 0, prob / np.maximum(wsum, 1e-6), np.nan)
    prob[np.isnan(stack).any(0)] = np.nan
    return prob


t = time.time(); prob = predict_scene(post); print(f"\\n{(time.time() - t) / 60:.1f} min")
plt.figure(figsize=(14, 6)); plt.imshow(prob, cmap="inferno", vmin=0, vmax=1)
plt.colorbar(label="P(burned)", shrink=0.7); plt.title("Prithvi burn probability"); plt.axis("off"); plt.show()
""")

md("""
## 5. The classic method: dNBR

The **Normalized Burn Ratio** contrasts NIR (high for healthy plants) with SWIR2 (high for bare, burned ground):
`NBR = (NIR − SWIR2) / (NIR + SWIR2)`. **dNBR = NBR before − NBR after**; the USGS standard calls dNBR > 0.10 burned.

It needs a before image, which the model does not use. That turns out to be its strength, as section 6 shows.

Open water is left out of the comparison (**MNDWI** = (green − SWIR1) / (green + SWIR1) > 0 on either date): lakes
such as Lake Meredith change between dates for reasons that have nothing to do with fire.
""")
code("""
def nbr(s):
    return (s[3] - s[5]) / (s[3] + s[5])

def mndwi(s):
    return (s[1] - s[4]) / (s[1] + s[4])

dnbr = nbr(pre) - nbr(post)
water = (mndwi(pre) > 0) | (mndwi(post) > 0)
valid = np.isfinite(prob) & np.isfinite(dnbr) & ~water
print(f"open water left out: {water.sum() * ACRES_PER_PX:,.0f} acres")
plt.figure(figsize=(14, 6)); plt.imshow(np.where(valid, dnbr, np.nan), cmap="BrBG_r", vmin=-0.3, vmax=0.3)
plt.colorbar(label="dNBR", shrink=0.7); plt.title("dNBR (brown = darker after the fire)"); plt.axis("off"); plt.show()
""")

md("""
## 6. The change check

On its own, Prithvi finds almost all of the burn but also flags dark, **unburned** rangeland: from a single image,
dark grass can look like a fresh scar. dNBR knows whether a place changed, but in February the grass was dormant and
already brown, so burning it barely moved the index.

So the two are combined: group the model's burned pixels into connected patches and **keep a patch only if its median
dNBR is above 0**, i.e. the ground actually got darker. The cutoff, zero, means "no change"; it is not tuned to the
answer key. (Checking pixel by pixel instead of by patch throws away real burn where dNBR is noisy.)
""")
code("""
model_burned = (prob > 0.5) & valid
labels, n = ndimage.label(model_burned, structure=np.ones((3, 3)))
patch_median = ndimage.median(np.nan_to_num(dnbr), labels, np.arange(1, n + 1))
keep = np.concatenate([[False], patch_median > 0])
final = keep[labels]
dropped = model_burned & ~final
print(f"{n} model patches; {(patch_median <= 0).sum()} dropped, "
      f"{dropped.sum() * ACRES_PER_PX:,.0f} acres removed")
print(f"median dNBR: dropped pixels {np.median(dnbr[dropped]):+.3f}, kept pixels {np.median(dnbr[final]):+.3f}, "
      f"unburned land {np.median(dnbr[valid & ~truth]):+.3f}")
""")

md("""
## 7. Scores against the official perimeters

- **Precision:** of everything a method called burned, the share inside an official perimeter.
- **Recall:** of everything inside the perimeters, the share the method found.
- **IoU:** overlap ÷ union; penalizes both mistakes. 1.0 is a perfect match.

As a fairness check, dNBR also gets its **best possible threshold**, picked by trying every value against the answer
key, which is an upper bound no real user would have. Note that official perimeters include unburned islands inside the fire
line, so 100% recall is not expected.
""")
code("""
def score(pred):
    tp = (pred & truth & valid).sum(); fp = (pred & ~truth & valid).sum(); fn = (~pred & truth & valid).sum()
    return dict(IoU=tp / (tp + fp + fn), precision=tp / (tp + fp), recall=tp / (tp + fn),
                F1=2 * tp / (2 * tp + fp + fn), acres=(pred & valid).sum() * ACRES_PER_PX)

ths = np.round(np.arange(0.02, 0.40, 0.01), 2)
best = ths[np.argmax([score((dnbr > t) & valid)["IoU"] for t in ths])]
methods = {"Prithvi + change check": final, "Prithvi alone": model_burned,
           "dNBR > 0.10 (USGS standard)": (dnbr > 0.10) & valid,
           f"dNBR > {best:.2f} (best, uses answer key)": (dnbr > best) & valid}
table = pd.DataFrame({k: score(v) for k, v in methods.items()}).T
print(f"official: {(truth & valid).sum() * ACRES_PER_PX:,.0f} acres")
table.style.format({"IoU": "{:.3f}", "precision": "{:.3f}", "recall": "{:.3f}", "F1": "{:.3f}", "acres": "{:,.0f}"})
""")
code("""
rows = []
for _, f in fires.iterrows():
    m = rasterize([(f.geometry, 1)], out_shape=(H, W), transform=TRANSFORM).astype(bool) & valid
    rows.append({"fire": f.poly_IncidentName, "acres": m.sum() * ACRES_PER_PX,
                 **{k: v[m].mean() for k, v in list(methods.items())[:3]}})
per_fire = pd.DataFrame(rows).set_index("fire")
per_fire.style.format({c: ("{:,.0f}" if c == "acres" else "{:.0%}") for c in per_fire.columns}) \\
    .set_caption("Share of each official perimeter found")
""")

md("## 8. Maps")
code("""
COLORS = {"agree": (1, .78, .15), "extra": (.9, .2, .75), "missed": (.25, .85, .95)}

def agreement(pred, base=post_rgb, alpha=0.75):
    im = base.copy()
    for m, c in ((pred & truth, COLORS["agree"]), (pred & ~truth & valid, COLORS["extra"]),
                 (~pred & truth & valid, COLORS["missed"])):
        im[m] = (1 - alpha) * im[m] + alpha * np.array(c)
    return im

fig, axes = plt.subplots(3, 1, figsize=(14, 18))
for a, (name, pred) in zip(axes, list(methods.items())[:3]):
    s = score(pred)
    a.imshow(agreement(pred)); a.axis("off")
    a.set_title(f"{name}: IoU {s['IoU']:.2f} · precision {s['precision']:.2f} · recall {s['recall']:.2f}")
axes[0].legend(handles=[Patch(color=COLORS["agree"], label="Burned: method and official agree"),
                        Patch(color=COLORS["extra"], label="Method only"),
                        Patch(color=COLORS["missed"], label="Official only (missed)")], loc="lower right")
plt.tight_layout(); plt.show()
""")

md("## 9. Save the result")
code("""
import rioxarray  # noqa: F401  (adds .rio)
import xarray as xr

da = xr.DataArray(final.astype("uint8"), dims=("y", "x"),
                  coords={"y": Y1 - RES * (np.arange(H) + 0.5), "x": X0 + RES * (np.arange(W) + 0.5)})
da = da.rio.write_crs(CRS).rio.write_nodata(255)
da.rio.to_raster("burn_scar_final.tif", compress="deflate")
print("wrote burn_scar_final.tif (1 = burned, EPSG:32614, 30 m)")
""")

md("""
## Credits and limits

- Imagery: NASA HLS v2 (contains modified Copernicus Sentinel-2 data) via the Microsoft Planetary Computer.
- Model: Prithvi-EO-2.0-300M-BurnScars, NASA/IBM, Apache-2.0. Perimeters: NIFC WFIGS (public domain).
- Known limits: unburned islands inside the official perimeters count as "missed" even when the map is right (most of
  the cyan "missed" area looks unchanged between the before and after images); one fire, one season.

Interactive map of these results: see the repository README.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}
out = Path(__file__).resolve().parent.parent / "notebooks/burn_scar_prithvi.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
