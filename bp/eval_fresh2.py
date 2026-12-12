"""ONE-SHOT frozen evaluation, batch 4 (§13 final number).

Stack v2 (frozen 12.12 by sha256 BEFORE this run):
  full  = bp_FT3.pt, 3 scales (0.92/1.0/1.08)          — sys votes
  sys   = bp_SYS_L.pt, valley locator row 0, dy ±0.05  — sys votes
  dia   = bp_DIA_L.pt, valley locator row 1, dy ±0.05  — dia votes
  pulse = bp_PULSE_F.pt, window 0.60–0.98, dy ±0.05   — pulse votes
  vote: majority, tie-break by mean loglik (as batch-3 harness)
  0/180: locate(c, rots=(0,2)) max ink-mass (frozen locator)
Per-band selection (locator sys/dia vs fixed pulse) declared on unified dev
holdout BEFORE batch-4 eval. Items: fresh_test.json, verdict ok/fixed.
No retraining, no iteration on this result.
"""
import json
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from bp_model import BPNet, decode
from bp_rows import locate

dev = 'cuda'


def load(ckpt):
    m = BPNet('A1', d=384, nl=12, i=472).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev))
    m.eval()
    return m


M = {'full': load('bp_FT3.pt'), 'sys': load('bp_SYS_L.pt'),
     'dia': load('bp_DIA_L.pt'), 'pulse': load('bp_PULSE_F.pt')}
REV = json.load(open('data/labels_reviewed.json'))
FRESH = set(json.load(open('data/fresh_test.json')))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}


def base_crop(fname):
    im = np.array(Image.open(f"data/orig_jpg/{fname}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = ARCH[fname]['bbox']
    c = im[int(y1/1000*H):int(y2/1000*H), int(x1/1000*W):int(x2/1000*W)]
    return cv2.resize(c, (384, 384))


def zoom384(c, s, dy=0.0):
    h, w = c.shape
    nh, nw = int(h * s), int(w * s)
    big = cv2.resize(c, (nw, nh))
    cy = max(0, min(int((nh - h) / 2 + dy * h), nh - h))
    cx = max(0, min(int((nw - w) / 2), nw - w))
    return big[cy:cy + h, cx:cx + w]


def locator_rows(c):
    """(k, humps) on 384-crop; None if locator fails."""
    k, humps = locate(c, (0, 2))
    if humps is None:
        return None
    return k, humps


def row_crop(g, lo, hi, dy):
    m = int(0.10 * (hi - lo))
    r = g[max(0, lo - m):min(384, hi + m), :]
    return zoom384(r, 1.0, dy=dy)  # s=1.0: dy no-op, как в harness batch 3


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


items = [(f, REV[f]) for f in sorted(FRESH)
         if f in REV and REV[f].get('verdict') in ('ok', 'fixed')
         and f in ARCH and ARCH[f].get('bbox')]
print(f"FROZEN TEST n={len(items)} (batch4 human-verified)")
ok = [0, 0, 0]
tri = 0
nolocator = 0
for f, r in items:
    c = base_crop(f)
    h = c.shape[0]
    sysv = [read(M['full'], zoom384(c, s), 14)
            for s in (0.92, 1.0, 1.08)]
    lr = locator_rows(c)
    if lr is None:
        nolocator += 1
        sysb = diav = []
        pulv = [read(M['pulse'], zoom384(c[int(0.60*h):int(0.98*h), :], 1.0,
                                         dy=dy), 6)
                for dy in (-0.05, 0.0, 0.05)]
        got = [-1, -1, vote(pulv)]
        want = [r['sys'], r['dia'], r['pulse']]
        for j in range(3):
            ok[j] += got[j] == want[j]
        tri += got == want
        continue
    k, humps = lr
    g = np.rot90(c, k).copy()
    sysb = [read(M['sys'], row_crop(g, *humps[0], dy=dy), 6)
            for dy in (-0.05, 0.0, 0.05)]
    diav = [read(M['dia'], row_crop(g, *humps[1], dy=dy), 6)
            for dy in (-0.05, 0.0, 0.05)]
    pulv = [read(M['pulse'], zoom384(c[int(0.60*h):int(0.98*h), :], 1.0,
                                     dy=dy), 6)
            for dy in (-0.05, 0.0, 0.05)]
    got = [vote(sysv + sysb), vote(diav), vote(pulv)]
    want = [r['sys'], r['dia'], r['pulse']]
    for j in range(3):
        ok[j] += got[j] == want[j]
    tri += got == want
    if got != want:
        print(f"  miss {f}: got {got} want {want}")
n = len(items)
print(f"locator failures: {nolocator}")
print(f"FRESH TEST RESULT: sys {ok[0]/n:.3f} dia {ok[1]/n:.3f} "
      f"pulse {ok[2]/n:.3f}  triple {tri/n:.3f}")
print("FRESH_DONE")
