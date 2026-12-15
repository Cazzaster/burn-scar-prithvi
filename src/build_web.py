"""Web map layers from data/cache/ (run src/compare.py first) -> web/data/.

Writes, all reprojected to Web Mercator (EPSG:3857) for Leaflet image overlays:
  pre.webp, post.webp            natural colour, one shared stretch so the fader compares like with like
  m_<method>.png                 agreement with the official perimeters: gold = both, magenta = method only,
                                 cyan = official only (missed); 75% opacity (user 12/14)
  perimeters.js                  official WFIGS perimeters (simplified 30 m) + per-fire share found per method
  meta.js                        bounds, dates, metrics per method
JS files (not JSON) so web/index.html also works opened straight from disk.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image
from rasterio.features import rasterize
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

sys.path.insert(0, str(Path(__file__).parent))
from hls import GRID_BOUNDS, GRID_CRS, Grid

ROOT = Path(__file__).resolve().parent.parent
C = ROOT / "data/cache"
OUT = ROOT / "web/data"
OUT.mkdir(parents=True, exist_ok=True)
CRS, WEB = "EPSG:32614", "EPSG:3857"
ALPHA = 191                                   # 75% opacity
COLORS = {1: (255, 199, 38), 2: (230, 51, 191), 3: (64, 217, 242)}

fires = gpd.read_file(ROOT / "data/reference/wfigs_area_feb_mar_2024.geojson").to_crs(CRS)
x0, y0, x1, y1 = fires.total_bounds
grid = Grid(GRID_CRS, GRID_BOUNDS)   # same grid as compare.py

post = np.load(C / "post.npz")["stack"]; pre = np.load(C / "pre.npz")["stack"]
prob = np.load(C / "prob.npy"); dnbr = np.load(C / "dnbr.npy")
truth = np.load(C / "truth.npy"); hybrid = np.load(C / "hybrid.npy")
assert truth.shape == grid.shape, (truth.shape, grid.shape)
valid = np.load(C / "valid.npy")    # data, cloud-free, not open water (compare.py)
metrics = json.loads((ROOT / "data/metrics_spike.json").read_text())

METHODS = {   # key: (label, mask, metrics key)
    "final": ("Prithvi + change check (final)", hybrid, "prithvi_change_checked"),
    "prithvi": ("Prithvi alone", (prob > 0.5) & valid, "prithvi"),
    "dnbr010": ("Classic dNBR > 0.10 (USGS standard)", (dnbr > 0.10) & valid, "dnbr_0.1"),
    "dnbr002": ("Classic dNBR > 0.02 (best threshold, uses the answer key)", (dnbr > 0.02) & valid, "dnbr_best_0.02"),
}

dst_t, dst_w, dst_h = calculate_default_transform(CRS, WEB, grid.width, grid.height, *grid.bounds)


def warp(a, resampling, fill):
    out = np.full((dst_h, dst_w), fill, dtype=a.dtype)
    reproject(a, out, src_transform=grid.transform, src_crs=CRS, dst_transform=dst_t, dst_crs=WEB,
              resampling=resampling, src_nodata=fill, dst_nodata=fill)
    return out


# --- imagery: shared stretch from the post image (joint over bands keeps natural colour)
rgb_post = np.stack([post[2], post[1], post[0]])
lo, hi = np.nanpercentile(rgb_post[:, ::4, ::4], [1, 99.5])
for name, stack in (("pre", pre), ("post", post)):
    bands = []
    for b in (2, 1, 0):
        v = np.clip((stack[b] - lo) / (hi - lo), 0, 1) ** 0.85
        v = np.where(np.isfinite(stack[b]), v, np.nan).astype("float32")
        bands.append(warp(v, Resampling.bilinear, np.nan))
    ok = np.all([np.isfinite(b) for b in bands], axis=0)
    rgba = np.dstack([(np.nan_to_num(b) * 255).astype(np.uint8) for b in bands] + [(ok * 255).astype(np.uint8)])
    Image.fromarray(rgba, "RGBA").save(OUT / f"{name}.webp", quality=82, method=6)

# --- agreement layers
for key, (label, pred, _) in METHODS.items():
    cls = np.zeros(grid.shape, np.uint8)
    cls[pred & truth] = 1
    cls[pred & ~truth & valid] = 2
    cls[~pred & truth & valid] = 3
    w = warp(cls, Resampling.nearest, 0)
    rgba = np.zeros((dst_h, dst_w, 4), np.uint8)
    for v, c in COLORS.items():
        rgba[w == v] = c + (ALPHA,)
    Image.fromarray(rgba, "RGBA").save(OUT / f"m_{key}.png", optimize=True)

# --- perimeters with the share of each fire every method found
ac = grid.res ** 2 / 4046.86
feats = []
for _, f in fires.iterrows():
    m = rasterize([(f.geometry, 1)], out_shape=grid.shape, transform=grid.transform).astype(bool) & valid
    found = {k: round(float(mask[m].mean()), 3) for k, (_, mask, _) in METHODS.items()}
    g = gpd.GeoSeries([f.geometry.simplify(30)], crs=CRS).to_crs("EPSG:4326").iloc[0]
    feats.append({"type": "Feature", "geometry": g.__geo_interface__,
                  "properties": {"name": f.poly_IncidentName, "acres": round(float(m.sum() * ac)), "found": found}})
gj = {"type": "FeatureCollection", "features": feats}
(OUT / "perimeters.js").write_text("window.PERIMETERS = " + json.dumps(gj, separators=(",", ":"),
                                   default=lambda o: round(o, 5)) + ";\n")

# --- meta
w0, s0, e0, n0 = transform_bounds(WEB, "EPSG:4326", dst_t.c, dst_t.f + dst_t.e * dst_h, dst_t.c + dst_t.a * dst_w, dst_t.f)
meta = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bounds": [[s0, w0], [n0, e0]], "official_acres": metrics["official_acres"],
        "date_pre": "Feb 8-25, 2024", "date_post": "Mar 10-12, 2024", "ignition": "Feb 26, 2024",
        "methods": {k: {"label": lab, **metrics[mk]} for k, (lab, _, mk) in METHODS.items()}}
(OUT / "meta.js").write_text("window.META = " + json.dumps(meta, indent=1) + ";\n")
for p in sorted(OUT.iterdir()):
    print(f"{p.name:18s} {p.stat().st_size / 1e6:6.2f} MB")
