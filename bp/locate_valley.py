"""Valley-based row locator: digit zone = span where profile >= q25 of max;
inside zone, smooth profile and split at the 2 deepest valleys (min separation
15% of zone). Test on dev photos: found-3 rate + zone/valley sanity."""
import json

import cv2
import numpy as np
from PIL import Image

LAB = json.load(open('data/labels_archive.json'))


def profile(gray):
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    return (th > 0).mean(axis=1)


def locate_humps(prof):
    mx = prof.max()
    if mx <= 0:
        return None
    on = prof >= 0.25 * mx
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return None
    a, b = idx[0], idx[-1]
    zone = b - a
    if zone < 0.35 * len(prof):        # digit zone must span most of crop
        return None
    p = np.convolve(prof[a:b + 1], np.ones(5) / 5, mode='same')
    # two deepest valleys with separation >= 15% of zone
    sep = int(0.15 * zone)
    order = np.argsort(p)
    cuts = []
    for i in order:
        if i < sep or i > zone - sep:
            continue
        if all(abs(i - c) >= sep for c in cuts):
            cuts.append(i)
        if len(cuts) == 2:
            break
    if len(cuts) < 2:
        return None
    cuts.sort()
    bounds = [0] + cuts + [zone]
    humps = [(a + bounds[j], a + bounds[j + 1]) for j in range(3)]
    if any((y - x) < 0.08 * len(prof) for x, y in humps):
        return None
    return humps


ok = fail = 0
rot = [0, 0, 0, 0]
centers = []
for r in LAB:
    if not r.get('bbox') or r.get('sys') is None:
        continue
    im = np.array(Image.open(f"data/orig_jpg/{r['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = r['bbox']
    c = cv2.resize(im[int(y1/1000*H):int(y2/1000*H),
                      int(x1/1000*W):int(x2/1000*W)], (384, 384))
    best = None
    for k in range(4):
        g = np.rot90(c, k) if k else c
        h = locate_humps(profile(g))
        if h:
            mass = sum(profile(g)[x:y + 1].sum() for x, y in h)
            if best is None or mass > best[2]:
                best = (k, h, mass)
    if best is None:
        fail += 1
    else:
        ok += 1
        rot[best[0]] += 1
        for x, y in best[1]:
            centers.append(((x + y) / 2) / 384)
n = ok + fail
print(f"photos={n} located={ok} ({ok/n:.1%}) not-recognized={fail} ({fail/n:.1%})")
print(f"orientation 0/90/180/270: {rot}")
cc = np.array(centers)
print(f"hump centers p10 {np.percentile(cc,10):.2f} p50 {np.percentile(cc,50):.2f} p90 {np.percentile(cc,90):.2f}")
