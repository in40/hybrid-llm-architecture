"""Numerical tilt diagnostics: real photos vs synthetic renderer.

For each real bbox crop: binarize, measure dominant text-line angle via Hough
segments (median angle of long near-horizontal strokes). Same for synthetic
train crops. If real |tilt| >> synthetic |tilt| — perspective/tilt is a real
domain-shift axis; if comparable — tilt is NOT the main gap driver.
"""
import glob
import json
import os

import cv2
import numpy as np
from PIL import Image


def tilt(im):
    """Text-line skew via projection-profile deskew: angle maximizing row-sum
    variance (rows of digits aligned). Returns degrees, 0 = upright."""
    th = cv2.adaptiveThreshold(im, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    best, best_a = -1.0, None
    h, w = th.shape
    for a in range(-40, 41, 2):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(th, M, (w, h), flags=cv2.INTER_NEAREST,
                           borderValue=0)
        prof = r.sum(1).astype(np.float64)
        v = np.var(prof)
        if v > best:
            best, best_a = v, a
    return float(best_a)


# --- real
LAB = json.load(open('data/labels_archive.json'))
real = []
for r in LAB:
    if r['sys'] is None or not r.get('bbox'):
        continue
    im = np.array(Image.open(f"data/orig_jpg/{r['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = r['bbox']
    x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
    crop = im[y1:y2, x1:x2]
    if min(crop.shape) < 32:
        continue
    t = tilt(cv2.resize(crop, (384, 384)))
    if t is not None:
        real.append(t)

# --- synthetic (train sample)
syn = []
for f in sorted(glob.glob('data/train/*.jpg'))[:200:2]:
    im = np.array(Image.open(f).convert('L'))
    t = tilt(im)
    if t is not None:
        syn.append(t)

for tag, arr in (('real', real), ('syn', syn)):
    a = np.abs(np.array(arr))
    print(f"{tag}: n={len(a)} |tilt| p50 {np.percentile(a, 50):.1f} "
          f"p75 {np.percentile(a, 75):.1f} p90 {np.percentile(a, 90):.1f} "
          f"max {a.max():.1f}")
print("DONE")
