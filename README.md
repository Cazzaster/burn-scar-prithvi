# Mapping a million-acre wildfire with a geospatial foundation model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cazzaster/burn-scar-prithvi/blob/main/notebooks/burn_scar_prithvi.ipynb)
**[Interactive map](https://cazzaster.github.io/burn-scar-prithvi/)**

The 2024 **Smokehouse Creek fire** burned more than a million acres of the Texas Panhandle, the largest wildfire in
Texas history. This project maps its burn scar from free 30 m satellite imagery with NASA/IBM's **Prithvi-EO-2.0**
foundation model, compares it with the classic dNBR index, and scores both against the official interagency fire
perimeters.

![Before, after, and the final burn map](docs/figures/fader.gif)

## Results

Scored pixel by pixel against the official perimeters of every wildfire in the study area that started before the
after image (Smokehouse Creek, Windy Deuce, Grape Vine Creek, North CIG, Red Mud Creek and Roughneck; 1.24M acres).

| Method | IoU | Precision | Recall | Burned acres |
|---|---|---|---|---|
| **Prithvi + change check (final)** | **0.937** | 0.961 | 0.973 | 1.25M |
| Prithvi alone | 0.832 | 0.852 | 0.973 | 1.41M |
| dNBR > 0.10 (USGS standard threshold) | 0.551 | 0.989 | 0.554 | 0.69M |
| dNBR > 0.02 (best threshold, picked with the answer key) | 0.770 | 0.912 | 0.832 | 1.13M |

![Four methods compared with the official perimeters](docs/figures/comparison.jpg)

Share of each large fire found by the final map: Smokehouse Creek 97.6%, Windy Deuce 97.0%, Grape Vine Creek 91.8%.

## What the comparison shows

- **The standard index misses almost half the fire.** The grass was winter-dormant and already brown, so burning it
  barely changed the Normalized Burn Ratio. dNBR at the USGS threshold finds 55% of the burned area (17% of Grape Vine
  Creek). Even its best possible threshold, chosen with the answer key, reaches IoU 0.770.
- **The model finds the burn but over-calls dark land.** Prithvi sees only the after image, so some dark, unburned
  rangeland looks like a fresh scar to it. Those patches have a median dNBR of about zero: nothing changed there.
- **A simple change check fixes that.** Group the model's burned pixels into connected patches and keep a patch only if
  its median dNBR is above 0 (the ground got darker). The cutoff means "no change"; it is not tuned to the answer key.
  Precision rises from 0.852 to 0.961 with no loss of recall.
- **Most of the remaining "misses" did not burn.** An official perimeter is the outer boundary of a fire, and it
  includes islands the fire skipped. The outlined areas below look the same before and after the fire. In the
  north-east, where half the misses are, about 93% of the missed area shows no change in dNBR or greenness. The other
  7% (about 1,240 acres) looks like weak real burn: dNBR +0.05 and greenness down slightly, but the model gives it
  only 0.28-0.37, under its 0.5 cutoff. A near-zero dNBR is not proof on its own in dormant grass; a severity
  product such as MTBS would settle it.

![Unburned islands inside the official perimeter](docs/figures/unburned_islands.jpg)

## How it works

1. **Imagery:** NASA Harmonized Landsat Sentinel-2 (HLS v2) from the Microsoft Planetary Computer, no login needed.
   Before: Feb 8-25, 2024; after: Mar 10-12, 2024. Several dates are mosaicked onto one 30 m grid (UTM 14N), with
   clouds removed using the HLS Fmask, because a "0% cloud" scene can still be mostly empty at a swath edge.
2. **Model:** [Prithvi-EO-2.0-300M-BurnScars](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars)
   through IBM's TerraTorch, run on the six HLS bands. A sliding window (512 px tiles, 256 px stride) with flip
   test-time augmentation and Hann-weighted blending avoids seams and dropped tiles.
3. **Baseline:** dNBR = NBR before − NBR after, at the USGS low-severity threshold of 0.10 and at the best threshold
   found by trying every value against the answer key.
4. **Answer key:** WFIGS Interagency Fire Perimeters (NIFC), every wildfire in the study area discovered between
   Feb 1 and Mar 12, 2024. Open water (MNDWI > 0 on either date; the HLS Fmask water flag for fresh downloads) is
   left out of the scores for every method (`--no-water-mask` keeps it).

## Run it

The quickest way is the Colab notebook: free T4 GPU, about 15 minutes, no setup or login. It downloads the imagery,
runs the model and reproduces the table above.

Locally:

    conda create -n prithvi python=3.11 && conda activate prithvi
    pip install terratorch==1.2.11 torchgeo==0.8.1 rioxarray pystac-client planetary-computer geopandas huggingface_hub
    # model files -> models/ (Prithvi_EO_V2_300M_BurnScars.pt, burn_scars_config.yaml) from
    # huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars
    python src/fetch_perimeters.py   # official perimeters -> data/reference/
    python src/compare.py            # imagery -> Prithvi + dNBR -> scores (data/metrics_spike.json)
    python src/build_web.py          # map layers -> web/data/
    python src/make_figures.py       # README figures -> docs/figures/

| Path | What it is |
|---|---|
| `notebooks/burn_scar_prithvi.ipynb` | Self-contained walkthrough with outputs (built by `tools/build_notebook.py`) |
| `src/` | Imagery loader, model wrapper, comparison, map and figure builders |
| `web/` | The interactive map (Leaflet, static files; also works opened from disk) |
| `data/` | Official perimeters and the scores |

## Limits

- One fire, one season. Dormant winter grass is the hard case for dNBR; in green summer vegetation the gap between the
  methods would likely be smaller.
- Perimeters are a reference, not perfect truth: they include unburned islands, so 100% recall is not expected.
- The after images were taken two weeks after ignition, so very light burns may have faded.

## Credits

- Imagery: NASA HLS v2 (contains modified Copernicus Sentinel-2 data), via the Microsoft Planetary Computer.
- Model: Prithvi-EO-2.0-300M-BurnScars, NASA and IBM, Apache-2.0.
- Fire perimeters: WFIGS Interagency Fire Perimeters, National Interagency Fire Center (public domain).
- Map: Leaflet; basemap tiles as credited on the map.
