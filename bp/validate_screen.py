"""Валидация self-contained детектора экрана против VLM-bbox:
находимость, IoU, успешность локатора на self-bbox кропах."""
import json

import cv2
import numpy as np
from PIL import Image

from bp_rows import locate
from bp_screen import detect_screen, iou

REV = json.load(open('data/labels_reviewed.json'))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}
try:
    FRESH = set(json.load(open('data/fresh_test.json')))
except FileNotFoundError:
    FRESH = set()

groups = {'dev': [], 'batch4': []}
found = {'dev': 0, 'batch4': 0}
loc_ok = {'dev': 0, 'batch4': 0}
n = {'dev': 0, 'batch4': 0}
for f, rec in REV.items():
    if rec.get('verdict') == 'skip' or 'sys' not in rec or f not in ARCH:
        continue
    g = 'batch4' if f in FRESH else 'dev'
    n[g] += 1
    im = np.array(Image.open(f"data/orig_jpg/{f}").convert('L'))
    own = detect_screen(im)
    if own is None:
        continue
    found[g] += 1
    vlm = ARCH[f].get('bbox')
    if vlm:
        groups[g].append(iou(own, vlm))
    H, W = im.shape
    x1, y1, x2, y2 = own
    c = cv2.resize(im[int(y1/1000*H):int(y2/1000*H),
                      int(x1/1000*W):int(x2/1000*W)], (384, 384))
    k, humps = locate(c, (0, 2))
    loc_ok[g] += humps is not None and len(humps) == 3

for g in ('dev', 'batch4'):
    ious = np.array(groups[g]) if groups[g] else np.array([0.0])
    print(f"{g}: кадров {n[g]}, экран найден {found[g]} "
          f"({found[g]/n[g]:.1%}), медиана IoU с VLM {np.median(ious):.3f}, "
          f"IoU>0.7: {(ious > 0.7).mean():.1%}, "
          f"локатор на self-bbox: {loc_ok[g]}/{n[g]} "
          f"({loc_ok[g]/n[g]:.1%})")
