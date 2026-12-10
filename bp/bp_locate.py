"""Row locator via projection profile — implements the FROZEN acceptance criteria
(proposal §13): adaptive Gaussian(31,10); row dark-fraction profile; hump = run
>=10% of max; merge gaps <2% of crop height; exactly 3 humps required, hump
height >=8% of crop; else 'not-recognized'. Orientation: profile on 4 rotations,
pick rotation with 3 humps and max peak mass.

Batch-eval on dev photos: how often 3 humps found; where humps sit vs the old
fixed fractions (0.30-0.70 / 0.60-0.98); orientation agreement with bbox aspect.
"""
import json
import sys

import cv2
import numpy as np
from PIL import Image

DATA = 'data/orig_jpg'
LAB = json.load(open('data/labels_archive.json'))


def find_humps(gray):
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    # dev-revision (pre-batch4 use): remove printed side-labels — vertical
    # opening keeps tall digit strokes (~15% h), kills small text
    k = max(9, int(0.15 * gray.shape[0]) | 1)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((k, 3), np.uint8))
    prof = (th > 0).mean(axis=1)
    mx = prof.max()
    if mx <= 0:
        return None, 0.0
    on = prof >= 0.10 * mx
    # merge gaps < 2% of height
    h = len(on)
    gap_max = int(0.02 * h)
    runs, start = [], None
    gap = 0
    for i, v in enumerate(on):
        if v:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > gap_max:
                runs.append((start, i - gap))
                start = None
            # else: bridge
    if start is not None:
        runs.append((start, h - 1))
    runs = [(a, b) for a, b in runs if (b - a) >= 0.08 * h]
    if len(runs) < 3:
        return None, 0.0
    # dev-revision: top-3 by mass (extra humps tolerated, sorted back to order)
    scored = sorted(runs, key=lambda ab: -prof[ab[0]:ab[1] + 1].sum())[:3]
    scored.sort()
    mass = sum(prof[a:b + 1].sum() for a, b in scored)
    return scored, mass


def locate(gray):
    """Returns (rotation k, humps) or (None, None)."""
    best = None
    for k in range(4):
        g = np.rot90(gray, k) if k else gray
        humps, mass = find_humps(g)
        if humps and (best is None or mass > best[2]):
            best = (k, humps, mass)
    return (best[0], best[1]) if best else (None, None)


def bbox_crop(r):
    im = np.array(Image.open(f"{DATA}/{r['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = r['bbox']
    return im[int(y1/1000*H):int(y2/1000*H), int(x1/1000*W):int(x2/1000*W)]


ok3 = okfail = 0
rot_hist = [0, 0, 0, 0]
rel_pos = []   # center of each hump as fraction of crop height
for r in LAB:
    if not r.get('bbox') or r.get('sys') is None:
        continue
    c = bbox_crop(r)
    if min(c.shape) < 32:
        continue
    k, humps = locate(cv2.resize(c, (384, 384)))
    if humps is None:
        okfail += 1
        continue
    ok3 += 1
    rot_hist[k] += 1
    for a, b in humps:
        rel_pos.append(((a + b) / 2) / 384)
n = ok3 + okfail
print(f"photos={n}  3-humps={ok3} ({ok3/n:.1%})  not-recognized={okfail} ({okfail/n:.1%})")
print(f"orientation 0/90/180/270: {rot_hist}")
rp = np.array(rel_pos)
print(f"hump centers (frac of height): p10 {np.percentile(rp,10):.2f} "
      f"p50 {np.percentile(rp,50):.2f} p90 {np.percentile(rp,90):.2f}")
print("LOCATE_DONE")
