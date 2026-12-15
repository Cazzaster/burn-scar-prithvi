window.META = {
 "generated": "2026-12-15T04:03:02+00:00",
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
 "official_acres": 1232233,
 "date_pre": "Feb 8-25, 2024",
 "date_post": "Mar 10-12, 2024",
 "ignition": "Feb 26, 2024",
 "methods": {
  "final": {
   "label": "Prithvi + change check (final)",
   "iou": 0.9336,
   "precision": 0.958,
   "recall": 0.9734,
   "f1": 0.9657,
   "burned_acres": 1252020
  },
  "prithvi": {
   "label": "Prithvi alone",
   "iou": 0.8297,
   "precision": 0.8489,
   "recall": 0.9734,
   "f1": 0.9069,
   "burned_acres": 1412940
  },
  "dnbr010": {
   "label": "Classic dNBR > 0.10 (USGS standard)",
   "iou": 0.5466,
   "precision": 0.9769,
   "recall": 0.5538,
   "f1": 0.7069,
   "burned_acres": 698539
  },
  "dnbr002": {
   "label": "Classic dNBR > 0.02 (best threshold, uses the answer key)",
   "iou": 0.763,
   "precision": 0.903,
   "recall": 0.8311,
   "f1": 0.8656,
   "burned_acres": 1134195
  }
 }
};
