"""TTA voting on the holdout: per field, read several crop variants and take
the majority (tie-break by mean log-likelihood). sys = full model x3 scales
+ sys-band model x3 windows; dia/pulse = band model x3 windows.
"""
import json
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from bp_model import BPNet, decode

dev = 'cuda'


def load(ckpt):
    m = BPNet('A1', d=384, nl=12, i=472).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev))
    m.eval()
    return m


M = {'full': load('bp_FT2.pt'), 'dia': load('bp_DIA.pt'),
     'pulse': load('bp_PULSE.pt'), 'sys': load('bp_SYS.pt')}
REV = json.load(open('data/labels_reviewed.json'))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}


def base_crop(fname):
    im = np.array(Image.open(f"data/orig_jpg/{fname}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = ARCH[fname]['bbox']
    return im[int(y1/1000*H):int(y2/1000*H), int(x1/1000*W):int(x2/1000*W)]


def zoom(c, s, dy=0.0):
    h, w = c.shape
    nh, nw = int(h * s), int(w * s)
    big = cv2.resize(c, (nw, nh))
    cy = int((nh - h) / 2 + dy * h)
    cx = int((nw - w) / 2)
    cy, cx = max(0, min(cy, nh - h)), max(0, min(cx, nw - w))
    return cv2.resize(big[cy:cy + h, cx:cx + w], (384, 384))


@torch.no_grad()
def read(m, c, mx):
    x = torch.tensor(cv2.resize(c, (384, 384)).astype(np.float32)[None, None]
                     / 255.0, device=dev)
    inp = torch.tensor([[12]], device=dev)
    ll = 0.0
    for _ in range(mx):
        lg = m(x, inp)[:, -1]
        nxt = lg.argmax(-1, keepdim=True)
        ll += F.log_softmax(lg, -1).gather(1, nxt).item()
        inp = torch.cat([inp, nxt], 1)
        if int(nxt) == 11:
            break
    parts = decode(inp[0, 1:].tolist()).split()
    try:
        return int(parts[0]), ll / max(1, len(parts))
    except (ValueError, IndexError):
        return -1, -9.0


def vote(vals):
    c = Counter(v for v, _ in vals)
    best = max(c.values())
    top = [v for v, n in c.items() if n == best]
    if len(top) == 1:
        return top[0]
    return max(top, key=lambda v: max(ll for val, ll in vals if val == v))


items = [(f, r) for f, r in REV.items()
         if r.get('verdict') != 'skip' and 'sys' in r]
items.sort(key=lambda t: -cv2.Laplacian(
    cv2.resize(base_crop(t[0]), (384, 384)), cv2.CV_32F).var())
hold = items[::5]

ok = [0, 0, 0]
tri = 0
for f, r in hold:
    c = base_crop(f)
    h = c.shape[0]
    sysv = [read(M['full'], zoom(c, s), 14) for s in (0.92, 1.0, 1.08)]
    sysb = [read(M['sys'], zoom(c[int(0.02*h):int(0.40*h), :], 1.0, dy=dy), 6)
            for dy in (-0.04, 0.0, 0.04)]
    diav = [read(M['dia'], zoom(c[int(0.30*h):int(0.70*h), :], 1.0, dy=dy), 6)
            for dy in (-0.05, 0.0, 0.05)]
    pulv = [read(M['pulse'], zoom(c[int(0.60*h):int(0.98*h), :], 1.0, dy=dy), 6)
            for dy in (-0.05, 0.0, 0.05)]
    got = [vote(sysv + sysb), vote(diav), vote(pulv)]
    want = [r['sys'], r['dia'], r['pulse']]
    for j in range(3):
        ok[j] += got[j] == want[j]
    tri += got == want
n = len(hold)
print(f"TTA HOLDOUT n={n}: sys {ok[0]/n:.3f} dia {ok[1]/n:.3f} "
      f"pulse {ok[2]/n:.3f}  triple {tri/n:.3f}")
print("DONE")
