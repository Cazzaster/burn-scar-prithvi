"""Shrink an executed notebook: convert PNG figure outputs to JPEG (full-extent maps are ~3 MB each as PNG).
Usage: python tools/notebook_jpeg.py notebooks/burn_scar_prithvi.ipynb"""
import base64
import io
import json
import sys

from PIL import Image

path = sys.argv[1]
nb = json.load(open(path))
n = 0
for cell in nb["cells"]:
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "image/png" in data:
            im = Image.open(io.BytesIO(base64.b64decode(data.pop("image/png")))).convert("RGB")
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=82, optimize=True)
            data["image/jpeg"] = base64.b64encode(buf.getvalue()).decode()
            n += 1
json.dump(nb, open(path, "w"), indent=1, ensure_ascii=False)
open(path, "a").write("\n")
print(f"{n} figures -> JPEG")
