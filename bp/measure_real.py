"""Measure real-screen stats from labeled archive to calibrate vector renderer:
digit geometry (h/LCD_h, w/h), contrast (digit/ghost/bg), blur, luminance."""
import json
import os

import cv2
import numpy as np
from PIL import Image

LAB = json.load(open('data/labels_archive.json'))
SRC = 'data/orig/orig_jpg'
stats = {'dh': [], 'dw': [], 'ghost_c': [], 'digit_c': [], 'blur': [], 'lum': []}
n_ok = 0
for row in LAB:
    if row['sys'] is None or not row.get('bbox'):
        continue
    im = np.array(Image.open(f"{SRC}/{row['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = row['bbox']
    x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
    lcd = im[y1:y2, x1:x2]
    if min(lcd.shape) < 150:
        continue
    zw = int(0.72 * lcd.shape[1])
    zone = lcd[:, :zw]
    th = cv2.adaptiveThreshold(zone, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 61, 12)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    prof = th.mean(axis=1)
    on = prof > max(1.5, prof.max() * 0.10)
    bands, s0 = [], None
    for y, v in enumerate(on):
        if v and s0 is None:
            s0 = y
        if not v and s0 is not None:
            if y - s0 > 0.07 * lcd.shape[0]:
                bands.append((s0, y))
            s0 = None
    if s0 is not None:
        bands.append((s0, len(on)))
    bands = [b for b in bands if b[1] - b[0] > 0.06 * lcd.shape[0]]
    if len(bands) != 3:
        continue
    n_ok += 1
    bg = np.median(lcd)
    stats['lum'].append(float(bg))
    stats['blur'].append(float(cv2.Laplacian(lcd, cv2.CV_32F).var()))
    for b0, b1 in bands:
        sub = lcd[b0:b1]
        dh = (b1 - b0) / lcd.shape[0]
        ink = sub < bg - 0.45 * (bg - np.percentile(sub, 5))
        cols = np.where(ink.any(axis=0))[0]
        if len(cols) < 5:
            continue
        w = (cols.max() - cols.min())
        nd = len(str(row['sys'])) if abs(dh - stats['dh'][-1] if stats['dh'] else dh) < 1 else 2
        stats['dh'].append(dh)
        # digit width: split runs
        con = ink.mean(axis=0) > 0.05
        runs, s = [], None
        for x, v in enumerate(con):
            if v and s is None:
                s = x
            if not v and s is not None:
                if x - s > 0.15 * (b1 - b0):
                    runs.append(x - s)
                s = None
        if runs:
            stats['dw'].append(np.median(runs) / (b1 - b0))
        dmask = ink
        if dmask.sum() > 50:
            stats['digit_c'].append(float(np.median(sub[dmask]) / bg))
json.dump({k: [round(float(np.percentile(v, p)), 3) for p in (10, 50, 90)]
           for k, v in stats.items() if v}, open('real_stats.json', 'w'), indent=1)
print('photos usable:', n_ok)
for k, v in stats.items():
    if v:
        print(k, 'p10/50/90:', [round(float(np.percentile(v, p)), 3) for p in (10, 50, 90)])
