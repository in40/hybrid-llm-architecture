"""Dev-замер rectification: доля успешных локаторов raw-bbox vs warped."""
import json

import cv2
import numpy as np
from PIL import Image

from bp_rect import rectify
from bp_rows import locate

REV = json.load(open('data/labels_reviewed.json'))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}
try:
    FRESH = set(json.load(open('data/fresh_test.json')))
except FileNotFoundError:
    FRESH = set()

stat = {'raw': [0, 0], 'warp': [0, 0], 'warp_found': 0, 'n': 0}
for f, rec in REV.items():
    if f in FRESH or rec.get('verdict') == 'skip' or 'sys' not in rec:
        continue
    if f not in ARCH or not ARCH[f].get('bbox'):
        continue
    im = np.array(Image.open(f"data/orig_jpg/{f}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = ARCH[f]['bbox']
    raw = cv2.resize(im[int(y1/1000*H):int(y2/1000*H),
                        int(x1/1000*W):int(x2/1000*W)], (384, 384))
    wr, ok = rectify(im, ARCH[f]['bbox'])
    if not ok:
        wr = raw  # фолбэк
    else:
        stat['warp_found'] += 1
    for tag, c in (('raw', raw), ('warp', wr)):
        k, humps = locate(cv2.resize(c, (384, 384)), (0, 2))
        stat[tag][1] += 1
        stat[tag][0] += humps is not None and len(humps) == 3
    stat['n'] += 1

n = stat['n']
print(f"кадров dev: {n}; quad найден: {stat['warp_found']} "
      f"({stat['warp_found']/n:.1%})")
print(f"локатор 3 строки: raw {stat['raw'][0]}/{stat['raw'][1]} "
      f"({stat['raw'][0]/stat['raw'][1]:.3%}) | "
      f"warp {stat['warp'][0]}/{stat['warp'][1]} "
      f"({stat['warp'][0]/stat['warp'][1]:.3%})")
