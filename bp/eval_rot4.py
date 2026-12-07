"""Real eval WITH orientation normalization: try 0/90/180/270 rotations of
the crop, keep the decode with the highest sequence log-likelihood.
Reports per-value acc vs the no-rotation baseline on the same photos.
"""
import argparse
import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from bp_model import BPNet, decode

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='bp_MAIN_A1.pt')
ap.add_argument('--arm', default='A1')
a = ap.parse_args()
i = 480 if a.arm == 'A0' else 472
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m = BPNet(a.arm, d=384, nl=12, i=i).to(dev)
m.load_state_dict(torch.load(a.ckpt, map_location=dev))
m.eval()


@torch.no_grad()
def read_ll(x):
    """Greedy decode + summed log-prob (orientation confidence)."""
    inp = torch.tensor([[12]], device=dev)
    ll = 0.0
    for _ in range(14):
        lg = m(x, inp)[:, -1]
        nxt = lg.argmax(-1, keepdim=True)
        ll += F.log_softmax(lg, -1).gather(1, nxt).item()
        inp = torch.cat([inp, nxt], 1)
        if int(nxt) == 11:
            break
    parts = decode(inp[0, 1:].tolist()).split()
    try:
        got = [int(p) for p in parts[:3]]
    except ValueError:
        got = [-1, -1, -1]
    return got, ll


LAB = json.load(open('data/labels_archive.json'))
tot = 0
ok0 = [0, 0, 0]
ok4 = [0, 0, 0]
tri0 = tri4 = 0
rot_wins = [0, 0, 0, 0]
for r in LAB:
    if r['sys'] is None or not r.get('bbox'):
        continue
    im = np.array(Image.open(f"data/orig_jpg/{r['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = r['bbox']
    x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
    crop = im[y1:y2, x1:x2]
    if min(crop.shape) < 32:
        continue
    base = cv2.resize(crop, (384, 384))
    g0, _ = read_ll(torch.tensor(base.astype(np.float32)[None, None] / 255.0,
                                 device=dev))
    best = None
    for k, rot in enumerate((0, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180,
                             cv2.ROTATE_90_COUNTERCLOCKWISE)):
        c = np.rot90(base, k).copy() if k else base
        g, ll = read_ll(torch.tensor(c.astype(np.float32)[None, None] / 255.0,
                                     device=dev))
        if best is None or ll > best[1]:
            best = (g, ll, k)
    g4, _, kw = best
    rot_wins[kw] += 1
    want = [r['sys'], r['dia'], r['pulse']]
    tot += 1
    for j in range(3):
        ok0[j] += g0[j] == want[j]
        ok4[j] += g4[j] == want[j]
    tri0 += g0 == want
    tri4 += g4 == want
print(f"photos: {tot}")
print(f"no rotation:  per-value sys {ok0[0]/tot:.3f} dia {ok0[1]/tot:.3f} "
      f"pulse {ok0[2]/tot:.3f}  triple {tri0/tot:.3f}")
print(f"rot4 best-ll: per-value sys {ok4[0]/tot:.3f} dia {ok4[1]/tot:.3f} "
      f"pulse {ok4[2]/tot:.3f}  triple {tri4/tot:.3f}")
print(f"chosen rotation 0/90/180/270: {rot_wins}")
print("DONE")
