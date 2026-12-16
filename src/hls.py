"""Load HLS v2 (Landsat L30 + Sentinel-2 S30) from Microsoft Planetary Computer onto one fixed grid."""
from pathlib import Path

import numpy as np
import planetary_computer as pc
import pystac_client
import rioxarray as rxr
from affine import Affine
from rasterio.enums import Resampling

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
# Prithvi band order; HLS asset names differ between the two sensors.
BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
ASSETS = {
    "S30": dict(blue="B02", green="B03", red="B04", nir="B8A", swir1="B11", swir2="B12"),
    "L30": dict(blue="B02", green="B03", red="B04", nir="B05", swir1="B06", swir2="B07"),
}
# Study grid (EPSG:32614, 30 m): the answer-key perimeters + 3 km, snapped. Fixed so caches and the notebook match.
GRID_CRS, GRID_BOUNDS = "EPSG:32614", (235470, 3913110, 422700, 3994500)   # 6241 x 2713 pixels
FMASK_BAD = 0b1110   # bits 1-3: cloud, adjacent to cloud/shadow, cloud shadow
FMASK_WATER = 1 << 5   # bit 5: water


class Grid:
    """A fixed output grid: CRS, 30 m pixels, bounds snapped to the pixel size."""

    def __init__(self, crs, bounds, res=30):
        x0, y0, x1, y1 = bounds
        x0, y0 = np.floor(x0 / res) * res, np.floor(y0 / res) * res
        x1, y1 = np.ceil(x1 / res) * res, np.ceil(y1 / res) * res
        self.crs, self.res = crs, res
        self.bounds = (x0, y0, x1, y1)
        self.width, self.height = int((x1 - x0) / res), int((y1 - y0) / res)
        self.transform = Affine(res, 0, x0, 0, -res, y1)
        self.shape = (self.height, self.width)


def get_items(specs, bbox_wgs84):
    """specs: [(sensor 'S30'|'L30', 'YYYY-MM-DD', [MGRS tiles like '14SKE'] or None for all)], in priority order.
    A "0% cloud" scene can still be mostly no-data (edge of the satellite's swath), so list fallback dates too."""
    cat = pystac_client.Client.open(STAC, modifier=pc.sign_inplace)
    out = []
    for sensor, date, tiles in specs:
        found = {it.id.split(".")[2][1:]: it for it in
                 cat.search(collections=[f"hls2-{sensor.lower()}"], bbox=bbox_wgs84, datetime=date).items()}
        tiles = sorted(found) if tiles is None else tiles
        missing = [t for t in tiles if t not in found]
        if missing:
            raise RuntimeError(f"{sensor} {date}: no scene for tiles {missing} (found {sorted(found)})")
        out += [found[t] for t in tiles]
    return out


def _read(href, grid, resampling, nodata):
    da = rxr.open_rasterio(href).squeeze(drop=True)
    # Clip in the source CRS first (with a margin) so only the needed blocks are read over HTTP.
    from rasterio.warp import transform_bounds
    b = transform_bounds(grid.crs, da.rio.crs, *grid.bounds)
    m = 300
    try:
        da = da.rio.clip_box(b[0] - m, b[1] - m, b[2] + m, b[3] + m)
    except Exception:
        return None
    da = da.rio.write_nodata(nodata)
    return da.rio.reproject(grid.crs, transform=grid.transform, shape=grid.shape,
                            resampling=resampling, nodata=nodata).values


def load_stack(specs, grid, cache=None):
    """Mosaic scenes (priority order: earlier ids win) into a (6, H, W) reflectance stack; NaN = no data or cloud.
    The Fmask water flag (bit 5) of the scene that filled each pixel is cached alongside as "water" (see load_water)."""
    if cache and Path(cache).exists():
        return np.load(cache)["stack"]
    stack = np.full((len(BANDS),) + grid.shape, np.nan, "float32")
    water = np.zeros(grid.shape, bool)
    from rasterio.warp import transform_bounds
    for item in get_items(specs, transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)):
        sensor = item.id.split(".")[1]
        fm = _read(item.assets["Fmask"].href, grid, Resampling.nearest, 255)
        if fm is None:
            continue
        good = (fm != 255) & ((fm.astype("uint8") & FMASK_BAD) == 0)
        fill = good & np.isnan(stack[0])
        water[fill] = (fm[fill].astype("uint8") & FMASK_WATER) > 0
        for b, name in enumerate(BANDS):
            v = _read(item.assets[ASSETS[sensor][name]].href, grid, Resampling.bilinear, -9999)
            ok = fill & (v > -9999)
            stack[b][ok] = v[ok] * 0.0001
        print(f"  {item.id}: filled {fill.mean():.1%} of grid")
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, stack=stack, water=water)
    return stack


def load_water(cache):
    """Fmask water flag (bit 5) saved by load_stack, or None for caches written before 12/15 (no flag saved)."""
    z = np.load(cache)
    return z["water"] if "water" in z.files else None


def nbr(stack):
    nir, swir2 = stack[3], stack[5]
    return (nir - swir2) / (nir + swir2)


def mndwi(stack):
    """Modified Normalized Difference Water Index (green vs. SWIR1); > 0 is open water."""
    green, swir1 = stack[1], stack[4]
    return (green - swir1) / (green + swir1)
