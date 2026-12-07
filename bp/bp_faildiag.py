"""Failure analysis of the combined system on the 49-frame holdout.

Per frame: got vs want, per-field ok flags, decode log-likelihoods.
Saves a sheet (full | dia band | pulse band) for every FAILED frame and
prints digit-position stats — what to fix next.
"""
import json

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


m_full, m_dia, m_pulse = load('bp_FT2.pt'), load('bp_DIA.pt'), load('bp_PULSE.pt')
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
    ll = 0.0
    for _ in range(mx):
        lg = m(x, inp)[:, -1]
        nxt = lg.argmax(-1, keepdim=True)
        ll += F.log_softmax(lg, -1).gather(1, nxt).item()
        inp = torch.cat([inp, nxt], 1)
        if int(nxt) == 11:
            break
    toks = inp[0, 1:].tolist()
    parts = decode(toks).split()
    try:
        got = int(parts[0]) if parts else -1
    except ValueError:
        got = -1
    return parts, got, ll / max(1, len(toks))


items = [(f, r) for f, r in REV.items()
         if r.get('verdict') != 'skip' and 'sys' in r]
items.sort(key=lambda t: -cv2.Laplacian(crop_of(t[0]), cv2.CV_32F).var())
hold = items[::5]

fails = []
for idx, (f, r) in enumerate(hold):
    full, gsys, lls = read(m_full, crop_of(f), 14)
    _, gdia, lld = read(m_dia, crop_of(f, band=(0.30, 0.70)), 6)
    _, gpul, llp = read(m_pulse, crop_of(f, band=(0.60, 0.98)), 6)
    want = (r['sys'], r['dia'], r['pulse'])
    got = (gsys, gdia, gpul)
    flags = tuple(g == w for g, w in zip(got, want))
    if not all(flags):
        fails.append((f, got, want, flags, (lls, lld, llp)))
        print(f"FAIL {f}\n  got {got} want {want} ok={flags} "
              f"ll={lls:.2f}/{lld:.2f}/{llp:.2f}")

n_ok = len(hold) - len(fails)
print(f"\ntriple {n_ok}/{len(hold)} = {n_ok/len(hold):.3f}, fails={len(fails)}")
per = [sum(1 for _, _, _, fl, _ in fails if not fl[j]) for j in range(3)]
print(f"fail counts sys/dia/pulse: {per}")

# sheets for failed frames
import os
os.makedirs('fail_sheet', exist_ok=True)
for k, (f, got, want, flags, _) in enumerate(fails):
    a = crop_of(f)
    b = crop_of(f, band=(0.30, 0.70))
    c = crop_of(f, band=(0.60, 0.98))
    sep = np.full((384, 4), 128, np.uint8)
    sheet = np.concatenate([a, sep, b, sep, c], 1)
    Image.fromarray(sheet).save(f'fail_sheet/{k:02d}_{f[:16]}.jpg', quality=82)
print("SHEETS_DONE")
