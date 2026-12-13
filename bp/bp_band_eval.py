"""Eval-only для полосных чекпойнтов (тот же split, что bp_pulse:
REV минус fresh_test, сортировка по sharpness, каждый 5-й = holdout)."""
import argparse
import json

import cv2
import numpy as np
import torch
from PIL import Image

from bp_model import BPNet, decode
from bp_rows import locate

ap = argparse.ArgumentParser()
ap.add_argument('--target', required=True, choices=['sys', 'dia', 'pulse'])
ap.add_argument('--ckpt', required=True)
ap.add_argument('--band', default='0.60,0.98')
ap.add_argument('--locator', action='store_true')
ap.add_argument('--fallback', action='store_true')  # локатор-fail -> окно
a = ap.parse_args()
BLO, BHI = (float(x) for x in a.band.split(','))
ROWIDX = {'sys': 0, 'dia': 1, 'pulse': 2}

dev = 'cuda'
model = BPNet('A1', d=384, nl=12, i=472).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev))
model.eval()

REV = json.load(open('data/labels_reviewed.json'))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}
try:
    FRESH = set(json.load(open('data/fresh_test.json')))
except FileNotFoundError:
    FRESH = set()


def band_crop(fname):
    im = np.array(Image.open(f"data/orig_jpg/{fname}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = ARCH[fname]['bbox']
    c = im[int(y1/1000*H):int(y2/1000*H), int(x1/1000*W):int(x2/1000*W)]
    c = cv2.resize(c, (384, 384))
    if a.locator:
        k, humps = locate(c, (0, 2))  # только 0/180, как на валидации локатора
        if humps is None:
            if not a.fallback:
                return None
            # fallback: окно вместо разреза (кадр не выбрасываем)
            return cv2.resize(c[int(BLO * 384):int(BHI * 384), :], (384, 384))
        g = np.rot90(c, k).copy()
        lo, hi = humps[ROWIDX[a.target]]
        m = int(0.10 * (hi - lo))
        return cv2.resize(g[max(0, lo - m):min(384, hi + m), :], (384, 384))
    h = c.shape[0]
    return cv2.resize(c[int(BLO * h):int(BHI * h), :], (384, 384))


def to_t(c):
    return torch.tensor(c.astype(np.float32)[None] / 255.0, device=dev)


items = []
for f, rec in REV.items():
    if f in FRESH:
        continue
    if rec.get('verdict') == 'skip' or a.target not in rec:
        continue
    c = band_crop(f)
    if c is None:
        continue
    items.append({'f': f, 'crop': c, 'want': rec[a.target],
                  'sharp': cv2.Laplacian(c, cv2.CV_32F).var()})
items.sort(key=lambda it: -it['sharp'])
hold = items[::5]

ok = 0
with torch.no_grad():
    for it in hold:
        x = to_t(it['crop'])[None]
        inp = torch.tensor([[12]], device=dev)
        for _ in range(14):
            nxt = model(x, inp)[:, -1].argmax(-1, keepdim=True)
            inp = torch.cat([inp, nxt], 1)
            if int(nxt) == 11:
                break
        parts = decode(inp[0, 1:].tolist()).split()
        try:
            got = int(parts[0])
        except (ValueError, IndexError):
            got = -1
        ok += got == it['want']
print(f"BAND HOLDOUT {a.target} {'LOC' if a.locator else 'FIX'} "
      f"n={len(hold)}: acc {ok/len(hold):.3f}")
