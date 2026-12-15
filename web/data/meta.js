window.META = {
 "generated": "2026-12-15T22:42:50+00:00",
 "bounds": [
  [
   35.326250250026185,
   -101.93685637674447
  ],
  [
   36.0920549503005,
   -99.85087977232018
  ]
 ],
 "official_acres": 1235807,
 "date_pre": "Feb 8-25, 2024",
 "date_post": "Mar 10-12, 2024",
 "ignition": "Feb 26, 2024",
 "methods": {
  "final": {
   "label": "Prithvi + change check (final)",
   "iou": 0.9366,
   "precision": 0.9611,
   "recall": 0.9734,
   "f1": 0.9672,
   "burned_acres": 1251626
  },
  "prithvi": {
   "label": "Prithvi alone",
   "iou": 0.8324,
   "precision": 0.8518,
   "recall": 0.9734,
   "f1": 0.9085,
   "burned_acres": 1412341
  },
  "dnbr010": {
   "label": "Classic dNBR > 0.10 (USGS standard)",
   "iou": 0.5509,
   "precision": 0.9892,
   "recall": 0.5542,
   "f1": 0.7104,
   "burned_acres": 692442
  },
  "dnbr002": {
   "label": "Classic dNBR > 0.02 (best threshold, uses the answer key)",
   "iou": 0.7697,
   "precision": 0.9118,
   "recall": 0.8316,
   "f1": 0.8699,
   "burned_acres": 1127104
  }
 }
};
