"""Combined applied system eval on the SAME holdout:
sys/dia from FT2 (full crop), pulse from bp_PULSE (upscaled band).
Reports per-value and triple on n=49 holdout.
"""
import json
import random

import cv2
import numpy as np
import torch
from PIL import Image

from bp_model import BPNet, decode

dev = 'cuda'


def load(ckpt):
    m = BPNet('A1', d=384, nl=12, i=472).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev))
    m.eval()
    return m


m_full, m_pulse = load('bp_FT2.pt'), load('bp_PULSE.pt')
m_dia = load('bp_DIA.pt')
REV = json.load(open('data/labels_reviewed.json'))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}


def crop_of(fname, band=None):
    im = np.array(Image.open(f"data/orig_jpg/{fname}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = ARCH[fname]['bbox']
    x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
    if band:
        h = y2 - y1
        im = im[int(y1 + band[0] * h): int(y1 + band[1] * h), x1:x2]
    else:
        im = im[y1:y2, x1:x2]
    return cv2.resize(im, (384, 384))


@torch.no_grad()
def read(m, c, mx):
    x = torch.tensor(c.astype(np.float32)[None, None] / 255.0, device=dev)
    inp = torch.tensor([[12]], device=dev)
    for _ in range(mx):
        nxt = m(x, inp)[:, -1].argmax(-1, keepdim=True)
        inp = torch.cat([inp, nxt], 1)
        if int(nxt) == 11:
            break
    return decode(inp[0, 1:].tolist()).split()


items = [(f, r) for f, r in REV.items()
         if r.get('verdict') != 'skip' and 'sys' in r]
# same sharpness ordering as fine-tune splits
def shp(f):
    return cv2.Laplacian(crop_of(f), cv2.CV_32F).var()


items.sort(key=lambda t: -shp(t[0]))
hold = items[::5]
ok = [0, 0, 0]
tri = 0
for f, r in hold:
    full = read(m_full, crop_of(f), 14)
    dia = read(m_dia, crop_of(f, band=(0.30, 0.70)), 6)
    pulse = read(m_pulse, crop_of(f, band=(0.60, 0.98)), 6)
    try:
        got = [int(full[0]), int(dia[0]), int(pulse[0])]
    except (ValueError, IndexError):
        got = [-1, -1, -1]
    want = [r['sys'], r['dia'], r['pulse']]
    for j in range(3):
        ok[j] += got[j] == want[j]
    tri += got == want
n = len(hold)
print(f"COMBINED HOLDOUT n={n}: sys {ok[0]/n:.3f} dia {ok[1]/n:.3f} "
      f"pulse {ok[2]/n:.3f}  triple {tri/n:.3f}")
print("DONE")
