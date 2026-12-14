"""Spike: run Prithvi burn-scar model over the Smokehouse Creek fire and score it against the official perimeter."""
import sys, time
from pathlib import Path
import numpy as np, geopandas as gpd, rioxarray as rxr, pystac_client, planetary_computer as pc
from rioxarray.merge import merge_arrays
from rasterio.features import rasterize
sys.path.insert(0, str(Path(__file__).parent))
from model import load_model, predict_chip

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "spike"; OUT.mkdir(parents=True, exist_ok=True)
perim = gpd.read_file(ROOT / "data/reference/smokehouse_creek_wfigs.geojson")
minx, miny, maxx, maxy = perim.total_bounds
PAD = 0.05
bbox = [minx - PAD, miny - PAD, maxx + PAD, maxy + PAD]
DATE = "2024-03-12"
BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]   # Blue, Green, Red, NIR narrow, SWIR1, SWIR2

cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
items = list(cat.search(collections=["hls2-s30"], bbox=bbox, datetime=DATE).items())
print(DATE, [i.id for i in items])

def load(asset):
    pieces = []
    for it in items:
        da = rxr.open_rasterio(it.assets[asset].href).squeeze(drop=True)
        b = perim.to_crs(da.rio.crs).total_bounds
        try: da = da.rio.clip_box(b[0]-1500, b[1]-1500, b[2]+1500, b[3]+1500)
        except Exception: continue
        pieces.append(da)
    return merge_arrays(pieces, nodata=-9999 if asset != "Fmask" else 255)

t = time.time()
stack = [load(b) for b in BANDS]
ref = stack[0]
fmask = load("Fmask")
print("grid", ref.shape, ref.rio.crs, f"{time.time()-t:.0f}s")
arr = np.stack([s.values for s in stack]).astype("float32")
nod = (arr == -9999).any(0)
arr = arr * 0.0001
cloud = ((fmask.values.astype("uint8") >> 1) & 0b111) > 0   # cloud, adjacent, shadow bits
arr[:, nod | cloud] = np.nan
print("no data", nod.mean().round(3), "cloud", cloud.mean().round(4))

model, means, stds, device, _ = load_model()
C, H, W = arr.shape
S, STEP = 512, 256
prob = np.zeros((H, W), "float32"); wsum = np.zeros((H, W), "float32")
win = np.outer(np.hanning(S), np.hanning(S)).astype("float32") + 1e-3   # blend overlapping chips smoothly
ys = list(range(0, max(H - S, 0) + 1, STEP)) + ([H - S] if (H - S) % STEP else [])
xs = list(range(0, max(W - S, 0) + 1, STEP)) + ([W - S] if (W - S) % STEP else [])
t = time.time()
for y in ys:
    for x in xs:
        chip = arr[:, y:y+S, x:x+S]
        if np.isnan(chip).all(): continue
        prob[y:y+S, x:x+S] += predict_chip(model, means, stds, device, chip) * win
        wsum[y:y+S, x:x+S] += win
print(f"{len(ys)*len(xs)} chips in {time.time()-t:.0f}s")
prob = np.where(wsum > 0, prob / np.maximum(wsum, 1e-6), np.nan)
prob[nod | cloud] = np.nan

allp = gpd.read_file(ROOT / "data/reference/wfigs_area_feb_mar_2024.geojson")
truth = rasterize(allp.to_crs(ref.rio.crs).geometry, out_shape=(H, W), transform=ref.rio.transform()).astype(bool)
valid = np.isfinite(prob)
pred = (prob > 0.5) & valid
tp = (pred & truth).sum(); fp = (pred & ~truth & valid).sum(); fn = (~pred & truth & valid).sum()
px_ac = 900 / 4046.86
print(f"IoU {tp/(tp+fp+fn):.3f}  precision {tp/(tp+fp):.3f}  recall {tp/(tp+fn):.3f}")
print(f"model burned {pred.sum()*px_ac:,.0f} ac (inside perimeter {tp*px_ac:,.0f}, outside {fp*px_ac:,.0f}); perimeter {truth.sum()*px_ac:,.0f} ac")
np.save(OUT / "prob.npy", prob); np.save(OUT / "truth.npy", truth)
rgb = np.clip(arr[[2, 1, 0]].transpose(1, 2, 0) / 0.2, 0, 1); np.save(OUT / "rgb.npy", np.nan_to_num(rgb).astype("float16"))
