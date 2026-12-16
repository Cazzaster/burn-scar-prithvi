"""Prithvi burn-scar model vs. classic dNBR, both scored against official WFIGS perimeters on the same pixels.

    python src/compare.py                    # open water left out (default)
    python src/compare.py --no-water-mask    # score open water too (the numbers before 12/15)
"""
import argparse, json, sys, time
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from hls import GRID_BOUNDS, GRID_CRS, Grid, load_stack, load_water, mndwi, nbr
from model import load_model, predict_scene

ap = argparse.ArgumentParser()
ap.add_argument("--no-water-mask", dest="water_mask", action="store_false",
                help="keep open water (e.g. Lake Meredith) in dNBR, Prithvi and the scores")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
CRS = "EPSG:32614"

# Scenes in priority order; later ones only fill pixels still empty (swath edges, clouds).
# Post-fire: as soon after containment as possible while the scar is still dark.
POST = [("S30", "2024-03-12", None), ("S30", "2024-03-10", None), ("L30", "2024-03-11", None), ("L30", "2024-03-10", None)]
# Pre-fire: last clear days before ignition on 2024-02-26 (winter-dormant grass changes little in 2-3 weeks).
PRE = [("S30", "2024-02-24", None), ("L30", "2024-02-25", None), ("S30", "2024-02-19", None), ("L30", "2024-02-08", None)]
DNBR_STANDARD = 0.10   # USGS/FIREMON lower bound of "low severity" burn (Key & Benson 2006)

fires = gpd.read_file(ROOT / "data/reference/wfigs_area_feb_mar_2024.geojson").to_crs(CRS)
x0, y0, x1, y1 = fires.total_bounds
grid = Grid(GRID_CRS, GRID_BOUNDS)
print("grid", grid.shape)


def scores(pred, truth, valid):
    tp = (pred & truth & valid).sum(); fp = (pred & ~truth & valid).sum(); fn = (~pred & truth & valid).sum()
    ac = grid.res ** 2 / 4046.86
    return dict(iou=round(tp / (tp + fp + fn), 4), precision=round(tp / (tp + fp), 4), recall=round(tp / (tp + fn), 4),
                f1=round(2 * tp / (2 * tp + fp + fn), 4), burned_acres=round(float((pred & valid).sum() * ac)))


t = time.time(); post = load_stack(POST, grid, CACHE / "post.npz"); print(f"post {time.time()-t:.0f}s")
t = time.time(); pre = load_stack(PRE, grid, CACHE / "pre.npz"); print(f"pre {time.time()-t:.0f}s")

if (CACHE / "prob.npy").exists():
    prob = np.load(CACHE / "prob.npy")
else:
    t = time.time(); model, means, stds, device, _ = load_model()
    prob = predict_scene(model, means, stds, device, post); np.save(CACHE / "prob.npy", prob)
    print(f"model {time.time()-t:.0f}s")

dnbr = nbr(pre) - nbr(post)
truth = rasterize(((g, 1) for g in fires.geometry), out_shape=grid.shape, transform=grid.transform).astype(bool)
# Open water is left out of scoring: lakes such as Lake Meredith change NBR between dates for reasons that have
# nothing to do with fire, which shows up as false dNBR "burn". HLS Fmask water (bit 5) when the cache has it
# (downloads after 12/15); older caches: MNDWI > 0 on either date (Xu 2006; burn scars raise SWIR1, so stay negative).
fm = [load_water(CACHE / f) for f in ("pre.npz", "post.npz")]
if not args.water_mask:
    water = np.zeros(grid.shape, bool)
elif all(w is not None for w in fm):
    water = fm[0] | fm[1]; print("water: HLS Fmask bit 5")
else:
    water = (mndwi(pre) > 0) | (mndwi(post) > 0); print("water: MNDWI > 0 (cache has no Fmask water layer)")
valid = np.isfinite(prob) & np.isfinite(dnbr) & ~water
print(f"valid {valid.mean():.1%} of grid, {(valid & truth).sum() / truth.sum():.1%} of the official burn area; "
      f"water {water.sum() * grid.res ** 2 / 4046.86:,.0f} acres masked")

def change_checked(prob, dnbr, min_dnbr=0.0):
    """Keep each connected burned patch from the model only if its median dNBR shows darkening (> 0).
    A single-date model can mistake dark, unburned rangeland for a scar; a real burn changes NBR."""
    pred = (prob > 0.5) & valid
    lab, n = ndimage.label(pred, structure=np.ones((3, 3)))
    med = ndimage.median(np.nan_to_num(dnbr), lab, np.arange(1, n + 1))
    keep = np.concatenate([[False], med > min_dnbr])
    return keep[lab]


hybrid = change_checked(prob, dnbr)
np.save(CACHE / "hybrid.npy", hybrid)
res = {"prithvi": scores(prob > 0.5, truth, valid), "prithvi_change_checked": scores(hybrid, truth, valid), f"dnbr_{DNBR_STANDARD}": scores(dnbr > DNBR_STANDARD, truth, valid)}
# Fairest possible baseline: the dNBR threshold that maximizes IoU *using the answer key* (an upper bound).
ths = np.round(np.arange(0.02, 0.40, 0.01), 2)
ious = [scores(dnbr > th, truth, valid)["iou"] for th in ths]
best = float(ths[int(np.argmax(ious))])
res[f"dnbr_best_{best}"] = scores(dnbr > best, truth, valid)
res["water_mask"] = bool(args.water_mask)
res["official_acres"] = round(float((truth & valid).sum() * grid.res ** 2 / 4046.86))

per_fire = {}
for _, f in fires.iterrows():
    m = rasterize([(f.geometry, 1)], out_shape=grid.shape, transform=grid.transform).astype(bool) & valid
    per_fire[f.poly_IncidentName] = {"acres": round(float(m.sum() * grid.res ** 2 / 4046.86)),
                                     "prithvi_recall": round(float((prob[m] > 0.5).mean()), 3),
                                     "checked_recall": round(float(hybrid[m].mean()), 3),
                                     "dnbr_recall": round(float((dnbr[m] > DNBR_STANDARD).mean()), 3)}
res["per_fire"] = per_fire
print(json.dumps(res, indent=1))
np.save(CACHE / "dnbr.npy", dnbr); np.save(CACHE / "truth.npy", truth); np.save(CACHE / "valid.npy", valid)
(ROOT / "data" / "metrics_spike.json").write_text(json.dumps(res, indent=1))
