"""Official answer key: every WFIGS wildfire perimeter that intersects the study area and was discovered between
2024-02-01 and the after-image date (2024-03-12). Source: NIFC WFIGS Interagency Perimeters (public domain).
Date filtering is done here, not in the ArcGIS query (its date filter missed Grape Vine Creek once)."""
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import requests

URL = ("https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
       "WFIGS_Interagency_Perimeters/FeatureServer/0/query")
BBOX = (-101.95, 35.30, -99.80, 36.12)          # study area, WGS84 (grid + margin)
START, END = datetime(2024, 2, 1, tzinfo=timezone.utc), datetime(2024, 3, 12, tzinfo=timezone.utc)
FIELDS = "OBJECTID,poly_IncidentName,poly_GISAcres,attr_FireDiscoveryDateTime,attr_IncidentTypeCategory,attr_UniqueFireIdentifier"


def fetch(bbox=BBOX) -> gpd.GeoDataFrame:
    r = requests.get(URL, params=dict(where="1=1", geometry=",".join(map(str, bbox)), geometryType="esriGeometryEnvelope",
                                      inSR=4326, spatialRel="esriSpatialRelIntersects", outFields=FIELDS, outSR=4326,
                                      f="geojson"), timeout=120)
    r.raise_for_status()
    g = gpd.GeoDataFrame.from_features(r.json()["features"], crs=4326)
    t = gpd.pd.to_datetime(g.attr_FireDiscoveryDateTime, unit="ms", utc=True)
    keep = (g.attr_IncidentTypeCategory == "WF") & (t >= START) & (t <= END)
    return g[keep].sort_values("poly_GISAcres", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    g = fetch()
    print(g[["OBJECTID", "poly_IncidentName", "poly_GISAcres"]].to_string())
    out = Path(__file__).resolve().parent.parent / "data/reference/wfigs_area_feb_mar_2024.geojson"
    g.to_file(out, driver="GeoJSON")
    print("wrote", out)
