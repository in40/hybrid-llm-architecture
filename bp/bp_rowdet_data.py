"""Dataset for the row detector: одна малая модель находит ТРИ строки цифр
на исходном фото — заменяет VLM-bbox + valley-локатор целиком.

Псевдо-метки: bbox (human-verified) + locate(c,(0,2)) (99.6% dev); кадры,
где локатор не разрезал — отброшены. Метка — 3 прямоугольника строк в
координатах ФОТО. Аугментации: glare/moire/blur/экспозиция + малый аффин
(маски варпаются вместе). batch 4 исключён (заморожен).
"""
import json
import os
import random

import cv2
import numpy as np
from PIL import Image

from bp_rows import locate

BASE = os.path.dirname(os.path.abspath(__file__))


def _row_boxes(fname, arch_bbox):
    """-> [(x1,y1,x2,y2)x3] в координатах фото, или None."""
    im = np.array(Image.open(os.path.join(BASE, 'data/orig_jpg', fname))
                  .convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = arch_bbox
    px1, py1 = int(x1 / 1000 * W), int(y1 / 1000 * H)
    px2, py2 = int(x2 / 1000 * W), int(y2 / 1000 * H)
    c = cv2.resize(im[py1:py2, px1:px2], (384, 384))
    k, humps = locate(c, (0, 2))
    if humps is None or len(humps) != 3:
        return None
    rows = []
    for lo, hi in humps:
        if k == 2:  # rot90(c,2): строка [lo,hi] в g = [383-hi,383-lo] в c
            lo, hi = 383 - hi, 383 - lo
        m = int(0.10 * (hi - lo))
        ry1 = py1 + (max(0, lo - m)) / 384 * (py2 - py1)
        ry2 = py1 + (min(384, hi + m)) / 384 * (py2 - py1)
        rows.append((px1, ry1, px2, ry2))
    return rows, (im, H, W)


def load_samples():
    REV = json.load(open(os.path.join(BASE, 'data/labels_reviewed.json')))
    ARCH = {r['file']: r for r in
            json.load(open(os.path.join(BASE, 'data/labels_archive.json')))}
    try:
        FRESH = set(json.load(open(os.path.join(BASE, 'data/fresh_test.json'))))
    except FileNotFoundError:
        FRESH = set()
    out, dropped = [], 0
    for f, rec in REV.items():
        if f in FRESH or rec.get('verdict') == 'skip' or 'sys' not in rec:
            continue
        a = ARCH.get(f)
        if not a or not a.get('bbox'):
            continue
        r = _row_boxes(f, a['bbox'])
        if r is None:
            dropped += 1
            continue
        out.append(f)
    return out, dropped


def _glare(img, rng):
    H, W = img.shape
    ov = np.zeros((H, W), np.float32)
    cv2.circle(ov, (int(rng.uniform(.1, .9) * W), int(rng.uniform(.1, .9) * H)),
               int(rng.uniform(.2, .5) * max(H, W)), 255, -1)
    ov = cv2.GaussianBlur(ov, (0, 0), 40)
    return np.clip(img.astype(np.float32) + ov * rng.uniform(.25, .6),
                   0, 255).astype(np.uint8)


def _moire(img, rng):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    ang, freq = rng.uniform(0, np.pi), rng.uniform(.15, .4)
    pat = np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * freq)
    pat = (pat - pat.min()) / (np.ptp(pat) + 1e-6) * rng.uniform(15, 45)
    return np.clip(img.astype(np.float32) + pat, 0, 255).astype(np.uint8)


def load_pair(fname, size=128, rng=None):
    """-> (img[size,size] uint8, masks[4,size,size] float) или None.
    Каналы 0-2: строки sys/dia/pulse; канал 3: pulse-окно 0.60-0.98 от bbox
    (ровно то, что ест замороженная PULSE_F). Все операции после ресайза."""
    r = _row_cache.get(fname)
    if r is None:
        rb = _row_boxes(fname, ARCH_IDX[fname])
        if rb is None:
            return None
        rows, (im0, H0, W0) = rb
        bx1, by1, bx2, by2 = ARCH_IDX[fname]
        px1, py1 = bx1 / 1000 * W0, by1 / 1000 * H0
        px2, py2 = bx2 / 1000 * W0, by2 / 1000 * H0
        win = (px1, py1 + 0.60 * (py2 - py1), px2, py1 + 0.98 * (py2 - py1))
        r = (rows, (H0, W0), win)
        _row_cache[fname] = r
    rows, (H, W), win = r
    im = np.array(Image.open(os.path.join(BASE, 'data/orig_jpg', fname))
                  .convert('L'))
    masks = np.zeros((4, H, W), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(rows):
        masks[i, int(y1):int(y2) + 1, int(x1):int(x2) + 1] = 1.0
    wx1, wy1, wx2, wy2 = win
    masks[3, int(wy1):int(wy2), int(wx1):int(wx2)] = 1.0
    img = cv2.resize(im, (size, size))
    masks = np.stack([cv2.resize(m, (size, size)) for m in masks])
    if rng:
        if rng.random() < .5:
            img = _glare(img, rng)
        if rng.random() < .5:
            img = _moire(img, rng)
        if rng.random() < .4:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.5, 2.0))
        img = np.clip(img.astype(np.float32) * rng.uniform(.7, 1.3)
                      + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
        if rng.random() < .6:  # малый аффин уже в 128x128
            ang, s = rng.uniform(-8, 8), rng.uniform(.85, 1.15)
            M = cv2.getRotationMatrix2D((size / 2, size / 2), ang, s)
            img = cv2.warpAffine(img, M, (size, size),
                                 borderMode=cv2.BORDER_REPLICATE)
            masks = np.stack([cv2.warpAffine(m, M, (size, size))
                              for m in masks])
    return img, masks


_s = load_samples()
ARCH_IDX = {r['file']: r['bbox'] for r in
            json.load(open(os.path.join(BASE, 'data/labels_archive.json')))
            if r.get('bbox')}
SAMPLES, DROPPED = _s
_row_cache = {}

if __name__ == '__main__':
    print(f'образцов: {len(SAMPLES)}, отброшено локатором: {DROPPED}')
    rng = random.Random(0)
    for i in range(3):
        im, mk = load_pair(SAMPLES[i * 97], 128, rng)
        vis = np.stack([im] * 3, -1)
        for ch, col in enumerate(((0, 255, 0), (0, 0, 255), (255, 0, 0))):
            vis[mk[ch] > .5] = col
        cv2.imwrite(f'/tmp/rowex_{i}.png', vis)
    print('примеры -> /tmp/rowex_*.png')
