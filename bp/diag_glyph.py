"""Measure REAL digit glyph geometry from archive crops (no manual clicking).

For the sharpest real photos: isolate digit blobs (connected components with
digit-like shape), measure per digit:
- aspect = w/h (renderer uses 0.46);
- thickness ratio t/h = 2*p90(distanceTransform)/h (renderer 0.115);
- slant deg = atan2(cx_top - cx_bot, h) (renderer ~0, jitter ±5.7deg);
then print medians vs renderer constants.
"""
import json

import cv2
import numpy as np
from PIL import Image

LAB = json.load(open('data/labels_archive.json'))

aspects, thick, slants, heights = [], [], [], []
n_imgs = 0
for r in LAB:
    if r['sys'] is None or not r.get('bbox'):
        continue
    im = np.array(Image.open(f"data/orig_jpg/{r['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = r['bbox']
    x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
    crop = im[y1:y2, x1:x2]
    if min(crop.shape) < 64:
        continue
    if cv2.Laplacian(cv2.resize(crop, (384, 384)), cv2.CV_32F).var() < 120:
        continue  # sharp subset
    n_imgs += 1
    up = cv2.resize(crop, (384, 384))
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(up, (3, 3), 0), 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(th)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (25 < h < 120 and 0.25 < w / h < 0.85 and area > 0.15 * w * h):
            continue
        mask = (th[y:y + h, x:x + w] > 0).astype(np.uint8)
        dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        aspects.append(w / h)
        thick.append(2 * np.percentile(dt[dt > 0], 90) / h)
        heights.append(h)
        top = mask[:h // 3]
        bot = mask[2 * h // 3:]
        cxt = np.average(np.arange(w), weights=top.sum(0) + 1e-6)
        cxb = np.average(np.arange(w), weights=bot.sum(0) + 1e-6)
        slants.append(np.degrees(np.arctan2(cxt - cxb, h / 1.5)))

a = np.array(aspects); t = np.array(thick); s = np.abs(np.array(slants))
print(f"images={n_imgs} digits={len(a)} h_med={np.median(heights):.0f}px")
print(f"aspect w/h:  p25 {np.percentile(a,25):.2f} p50 {np.median(a):.2f} p75 {np.percentile(a,75):.2f}   (renderer 0.46)")
print(f"t/h:         p25 {np.percentile(t,25):.3f} p50 {np.median(t):.3f} p75 {np.percentile(t,75):.3f}   (renderer 0.115)")
print(f"|slant| deg: p25 {np.percentile(s,25):.1f} p50 {np.median(s):.1f} p75 {np.percentile(s,75):.1f}   (renderer ~0)")
print("DONE")
