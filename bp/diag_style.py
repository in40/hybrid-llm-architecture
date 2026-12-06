"""What differs between real and synthetic digit strokes (numerical, no eyes).

For real bbox crops and synthetic train crops, both at 384:
- digit/bg contrast: (p95 - p5) over the darkest/brightest 5% (0..1);
- stroke thickness: median run length of digit pixels along rows;
- stroke fraction: share of pixels classified as digit;
- row count: number of horizontal text bands (profile gaps).
"""
import glob
import json

import cv2
import numpy as np
from PIL import Image


def stats(im):
    im = cv2.GaussianBlur(im, (3, 3), 0)
    th = cv2.adaptiveThreshold(im, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    prof = th.sum(1)
    bands = (prof > 0.05 * th.shape[1] * 255).astype(np.int8)
    n_bands = int(np.count_nonzero(np.diff(bands) == 1))
    runs = []
    for row in th[::4]:
        d = np.diff(np.concatenate(([0], row > 0, [0])).astype(np.int8))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for s, e in zip(starts, ends):
            if 2 <= e - s <= 40:
                runs.append(e - s)
    frac = float((th > 0).mean())
    p5, p95 = np.percentile(im, [5, 95])
    return frac, (np.median(runs) if runs else 0.0), (p95 - p5) / 255.0, n_bands


def agg(tag, imgs):
    fr, ru, co, bd = [], [], [], []
    for im in imgs:
        f, r, c, b = stats(im)
        fr.append(f); ru.append(r); co.append(c); bd.append(b)
    print(f"{tag}: frac {np.median(fr):.3f}  stroke_px {np.median(ru):.1f}  "
          f"contrast {np.median(co):.2f}  bands p50 {np.median(bd):.0f}")


real_imgs = []
LAB = json.load(open('data/labels_archive.json'))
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
    real_imgs.append(cv2.resize(crop, (384, 384)))
agg('real', real_imgs)

syn_imgs = [np.array(Image.open(f).convert('L'))
            for f in sorted(glob.glob('data/train/*.jpg'))[:200:2]]
agg('syn ', syn_imgs)
print("DONE")
