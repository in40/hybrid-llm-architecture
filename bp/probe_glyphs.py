"""Extract digit glyphs via fixed-cell grid (real LCDs have constant digit pitch).

Per photo: LCD crop -> digit zone (x 12..75% of width) -> Otsu threshold ->
row bands from y-projection (3 largest) -> grid pitch from the 3-digit sys row
-> slice cells right-aligned for each row -> labeled glyph cutouts.
"""
import json
import os

import cv2
import numpy as np
from PIL import Image

rows = json.load(open('data/labels.json'))
inv, fails = [], []
for r in rows:
    im = np.array(Image.open('data/raw/' + r['file']).convert('L'))
    h, w = im.shape
    x1, y1, x2, y2 = [int(v / 1000 * s) for v, s in zip(r['bbox'], [w, h, w, h])]
    lcd = im[y1:y2, x1:x2]
    H, W = lcd.shape
    zone = lcd[:, int(0.12 * W):int(0.75 * W)]
    _, th = cv2.threshold(zone, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    prof = th.mean(axis=1)
    on = prof > max(2.0, prof.max() * 0.12)
    bands, s0 = [], None
    for y, v in enumerate(on):
        if v and s0 is None:
            s0 = y
        if not v and s0 is not None:
            if y - s0 > 0.05 * H:
                bands.append((s0, y))
            s0 = None
    if s0 is not None:
        bands.append((s0, H))
    bands = sorted(bands, key=lambda b: -(b[1] - b[0]))[:3]
    bands = sorted(bands)
    vals = [str(r['sys']), str(r['dia']), str(r['pulse'])]
    if len(bands) != 3:
        fails.append((r['file'], 'bands', len(bands)))
        continue
    # grid pitch: from widest band (sys, 3 digits): right edge / pitch
    right = max(int(np.where(th[b[0]:b[1]].any(axis=0))[0].max()) for b in bands)
    left_sys = int(np.where(th[bands[0][0]:bands[0][1]].any(axis=0))[0].min())
    pitch = (right - left_sys + 1) / 3.0
    pdir = f"glyphs/{r['file'][:8]}"
    os.makedirs(pdir, exist_ok=True)
    Image.fromarray(lcd).save(f"{pdir}/lcd.png")
    for gi, (b0, b1) in enumerate(bands):
        nd = len(vals[gi])
        for k in range(nd):
            cx1 = int(right - (nd - k) * pitch)
            cx2 = int(right - (nd - k - 1) * pitch)
            sub = lcd[max(0, b0 - 4):b1 + 4, max(0, cx1 - 3):cx2 + 3]
            d = vals[gi][k]
            Image.fromarray(sub).save(f"{pdir}/r{gi}k{k}_d{d}.png")
            inv.append({'photo': r['file'][:8], 'row': gi, 'k': k, 'digit': d,
                        'w': int(sub.shape[1]), 'h': int(sub.shape[0]),
                        'pitch': round(pitch, 1)})
json.dump(inv, open('glyphs/inventory.json', 'w'), indent=1)
print('glyphs:', len(inv), 'fails:', fails)
from collections import Counter
print('per digit:', dict(sorted(Counter(i['digit'] for i in inv).items())))
# contact sheet of all glyphs
if inv:
    cell = 96
    n = len(inv)
    sheet = Image.new('L', (cell * 10, cell * ((n // 10) + 1)), 40)
    for i, g in enumerate(inv):
        im = Image.open(f"glyphs/{g['photo']}/r{g['row']}k{g['k']}_d{g['digit']}.png")
        im.thumbnail((cell - 4, cell - 4))
        sheet.paste(im, ((i % 10) * cell, (i // 10) * cell))
    sheet.save('/tmp/glyphs_sheet.png')
    print('sheet /tmp/glyphs_sheet.png')
