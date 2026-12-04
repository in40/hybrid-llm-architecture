"""Extract ROW strips v3: LCD segmentation -> in-LCD digit threshold -> deskew -> bands.

Yield-focused: strips are full digit rows (value strings) for row-composition.
"""
import json
import os

import cv2
import numpy as np
from PIL import Image

LAB = json.load(open('data/labels_archive.json'))
SRC = 'data/orig/orig_jpg'
os.makedirs('rows', exist_ok=True)
index, stats = [], {'no_lcd': 0, 'bands': 0, 'gate': 0, 'ok': 0}

for row in LAB:
    if row['sys'] is None or not row.get('bbox'):
        continue
    im = np.array(Image.open(f"{SRC}/{row['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = row['bbox']
    x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
    crop = im[y1:y2, x1:x2]
    if min(crop.shape) < 80:
        continue
    # 1) LCD mask: dark region vs bright body
    _, lm = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lm = cv2.morphologyEx(lm, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, cs, _ = cv2.connectedComponentsWithStats(lm, 8)
    if n < 2:
        stats['no_lcd'] += 1
        continue
    big = 1 + int(np.argmax(cs[1:, 4]))
    if cs[big, 4] < 0.2 * crop.size:
        stats['no_lcd'] += 1
        continue
    lx, ly, lw, lh = cs[big, :4]
    lcd = crop[ly:ly+lh, lx:lx+lw]
    # 2) digits within LCD: darker than LCD bg
    bg = np.median(lcd)
    lo = np.percentile(lcd, 5)
    th = ((lcd < bg - 0.45 * (bg - lo)) * 255).astype(np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # 3) deskew by projection variance
    small = cv2.resize(th, (max(1, th.shape[1] // 4), max(1, th.shape[0] // 4)))
    best, ang = -1, 0
    for a in range(-18, 19, 2):
        M = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), a, 1.0)
        r = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]))
        v = float(np.var(r.mean(axis=1)))
        if v > best:
            best, ang = v, a
    if abs(ang) > 1:
        M = cv2.getRotationMatrix2D((lcd.shape[1] / 2, lcd.shape[0] / 2), ang, 1.0)
        lcd = cv2.warpAffine(lcd, M, (lcd.shape[1], lcd.shape[0]), borderValue=int(bg))
        th = cv2.warpAffine(th, M, (th.shape[1], th.shape[0]))
    # 4) bands
    prof = th.mean(axis=1)
    on = prof > max(1.0, prof.max() * 0.08)
    bands, s0 = [], None
    for y, v in enumerate(on):
        if v and s0 is None:
            s0 = y
        if not v and s0 is not None:
            if y - s0 > 0.06 * lcd.shape[0]:
                bands.append((s0, y))
            s0 = None
    if s0 is not None:
        bands.append((s0, len(on)))
    bands = [b for b in bands if b[1] - b[0] > 0.05 * lcd.shape[0]]
    vals = [str(row['sys']), str(row['dia']), str(row['pulse'])]
    if len(bands) != 3:
        stats['bands'] += 1
        continue
    strips, ok = [], True
    for gi, (b0, b1) in enumerate(bands):
        sub = lcd[max(0, b0-6):b1+6]
        sharp = cv2.Laplacian(sub, cv2.CV_32F).var()
        if sharp < 12:
            ok = False
        strips.append((sub, vals[gi], float(sharp)))
    if not ok:
        stats['gate'] += 1
        continue
    bgp = lcd[:max(4, int(0.10*lcd.shape[0])), :max(4, int(0.25*lcd.shape[1]))]
    for gi, (sub, val, sharp) in enumerate(strips):
        Image.fromarray(sub).save(f"rows/{row['file'][:8]}_r{gi}.png")
        index.append({'file': row['file'], 'row': gi, 'value': val,
                      'sharp': round(sharp, 1), 'h': int(sub.shape[0]),
                      'w': int(sub.shape[1]),
                      'bg_mean': round(float(np.median(bgp)), 1),
                      'bg_std': round(float(bgp.std()), 1)})
    Image.fromarray(bgp).save(f"rows/bg_{row['file'][:8]}.png")
    stats['ok'] += 1
json.dump(index, open('rows/rows_index.json', 'w'), indent=1)
print(stats, 'strips:', len(index))
from collections import Counter
print('unique values per row:', {k: len({i['value'] for i in index if i['row'] == k}) for k in (0, 1, 2)})
