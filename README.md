# burn-scar-prithvi

Burned-area mapping with NASA/IBM's Prithvi-EO-2.0 foundation model (fine-tuned burn-scar checkpoint), scored against
official interagency fire perimeters. Demo event: the 2024 Smokehouse Creek fire, Texas Panhandle. Portfolio project,
going public once polished (plan: `../docs/PORTFOLIO_BURN_SCAR_PLAN_2026-12-14.md`).

    conda create -n prithvi python=3.11 && conda activate prithvi
    pip install terratorch rioxarray pystac-client planetary-computer geopandas huggingface_hub
    # model files -> models/ (Prithvi_EO_V2_300M_BurnScars.pt, burn_scars_config.yaml) from
    # huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars
    python src/compare.py         # HLS (Planetary Computer) -> Prithvi + dNBR -> scores vs. WFIGS perimeters

Data: HLS v2 (NASA, via Microsoft Planetary Computer, no login), WFIGS Interagency Fire Perimeters (NIFC, public
domain) in `data/reference/`. Model: Apache-2.0.
