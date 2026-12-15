window.META = {
 "generated": "2026-12-15T04:09:35+00:00",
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
 "official_acres": 1236226,
 "date_pre": "Feb 8-25, 2024",
 "date_post": "Mar 10-12, 2024",
 "ignition": "Feb 26, 2024",
 "methods": {
  "final": {
   "label": "Prithvi + change check (final)",
   "iou": 0.9365,
   "precision": 0.9611,
   "recall": 0.9734,
   "f1": 0.9672,
   "burned_acres": 1252020
  },
  "prithvi": {
   "label": "Prithvi alone",
   "iou": 0.8323,
   "precision": 0.8517,
   "recall": 0.9734,
   "f1": 0.9085,
   "burned_acres": 1412940
  },
  "dnbr010": {
   "label": "Classic dNBR > 0.10 (USGS standard)",
   "iou": 0.5482,
   "precision": 0.9807,
   "recall": 0.5542,
   "f1": 0.7082,
   "burned_acres": 698539
  },
  "dnbr002": {
   "label": "Classic dNBR > 0.02 (best threshold, uses the answer key)",
   "iou": 0.7658,
   "precision": 0.9064,
   "recall": 0.8316,
   "f1": 0.8673,
   "burned_acres": 1134195
  }
 }
};
