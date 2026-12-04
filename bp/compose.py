"""Row-composition renderer: assemble synthetic screens from REAL row strips.

Canvas = real bg patch (upscaled + gradient + grain); three row strips
(sys/dia/pulse) chosen by target value from different source photos,
relit to canvas, right-aligned, then phone-pipeline augmentations.
Mix with vector renderer later for value coverage.
"""
import json
import os
import random

import cv2
import numpy as np
from PIL import Image

IDX = json.load(open('rows/rows_index.json'))
BGS = [f"rows/{f}" for f in os.listdir('rows') if f.startswith('bg_')]
POOL = {r: {} for r in (0, 1, 2)}
for i in IDX:
    if i['value'] and i['value'] != 'None':
        POOL[i['row']].setdefault(i['value'], []).append(i)
# canonical row geometry on 384x384 canvas: (yc, target_h)
GEO = {0: (0.22, 140), 1: (0.52, 140), 2: (0.82, 90)}
X_RIGHT = 360


def strip_right_edge(strip):
    """Right edge of DIGITS (thick ink), not thin label text: column with
    dark-pixel count above 15% of height, scanning from right."""
    ink = strip < np.median(strip) - 25
    colcount = ink.sum(axis=0)
    good = np.where(colcount > 0.15 * strip.shape[0])[0]
    return int(good.max()) if len(good) else strip.shape[1] - 1


def relit(strip, mu, sigma):
    s = strip.astype(np.float32)
    m = np.median(s)
    sd = max(s.std(), 1.0)
    return np.clip((s - m) * (sigma / sd) + mu, 0, 255)


def make_canvas(mu):
    return np.full((384, 384), mu, np.float32)


def compose_one(rr):
    mu = rr.gauss(150, 22)
    sigma = rr.uniform(12, 24)
    canvas = make_canvas(mu)
    vals = {}
    for r in (0, 1, 2):
        keys = list(POOL[r])
        vals[r] = keys[rr.randrange(len(keys))]
    used = set()
    for r in (0, 1, 2):
        cands = [c for c in POOL[r][vals[r]] if c['file'] not in used] or POOL[r][vals[r]]
        pick = cands[rr.randrange(len(cands))]
        used.add(pick['file'])
        strip = np.array(Image.open(f"rows/{pick['file'][:8]}_r{r}.png").convert('L')).astype(np.float32)
        re_ = strip_right_edge(strip)
        strip = strip[:, :re_ + 5]
        yc, th = GEO[r]
        scale = th / strip.shape[0]
        strip = cv2.resize(strip, (max(1, int(strip.shape[1] * scale)), th))
        strip = relit(strip, mu, sigma)
        x0 = X_RIGHT - strip.shape[1]
        y0 = int(yc * 384 - th / 2)
        if x0 < 0:
            strip = strip[:, -x0:]
            x0 = 0
        h, w = strip.shape
        canvas[y0:y0 + h, x0:x0 + w] = strip
    return canvas, (vals[0], vals[1], vals[2])


def augment(a, rr):
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1 + 0.15 * ((xx / w - 0.5) * rr.uniform(-1, 1) + (yy / h - 0.5) * rr.uniform(-1, 1))
    a = np.clip(a.astype(np.float32) * grad, 0, 255)
    if rr.random() < 0.7:
        d = 0.04
        pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jit = np.float32([[rr.uniform(-d, d) * w, rr.uniform(-d, d) * h] for _ in range(4)])
        a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(pts, pts + jit), (w, h),
                                borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(a, cv2.getRotationMatrix2D((w/2, h/2), rr.uniform(-4, 4), 1.0),
                       (w, h), borderMode=cv2.BORDER_REPLICATE)
    a = cv2.GaussianBlur(a, (3, 3), rr.uniform(0.5, 1.8))
    if rr.random() < 0.2:
        k = rr.choice([5, 7])
        M = np.zeros((k, k)); M[k // 2] = 1 / k
        a = cv2.filter2D(a, -1, M)
    for _ in range(rr.randrange(0, 3)):
        ov = np.zeros((h, w), np.float32)
        cv2.ellipse(ov, (rr.randrange(0, w), rr.randrange(0, h)),
                    (rr.randrange(40, 130), rr.randrange(30, 90)), rr.uniform(0, 180),
                    0, 360, 1.0, -1)
        ov = cv2.GaussianBlur(ov, (0, 0), 40)
        a = np.clip(a.astype(np.float32) + ov * rr.uniform(15, 55), 0, 255)
    a = a.astype(np.float32) * rr.uniform(0.75, 1.15) + rr.uniform(-10, 10)
    a = np.clip(a, 0, 255).astype(np.uint8)
    a = a.astype(np.float32) + np.random.default_rng(rr.randrange(1 << 31)).normal(
        0, rr.uniform(2, 6), a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def main(n=24, out='data/syn3'):
    os.makedirs(out, exist_ok=True)
    for i in range(n):
        rr = random.Random(9000 + i)
        img, (s, d, p) = compose_one(rr)
        a = augment(img, rr)
        Image.fromarray(a).save(f'{out}/{i:05d}.jpg', quality=rr.randint(70, 88))
        json.dump({'sys': int(s), 'dia': int(d), 'pulse': int(p)},
                  open(f'{out}/{i:05d}.json', 'w'))
    print(f'composed {n} -> {out}')


if __name__ == '__main__':
    main()
