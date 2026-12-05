"""Evaluate trained BPNet on real archive photos (VLM labels).

Crop by VLM bbox (0-1000 norm) -> 384x384 -> greedy decode -> exact per-value
match. Reports overall + by sharpness bucket (Laplacian var of crop).
"""
import argparse
import json

import cv2
import numpy as np
import torch
from PIL import Image

from bp_model import BPNet, decode

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--arm', default='A1')
ap.add_argument('--d', type=int, default=384)
ap.add_argument('--nl', type=int, default=12)
ap.add_argument('--i', type=int, default=None)
ap.add_argument('--labels', default='data/labels_archive.json')
ap.add_argument('--src', default='data/orig/orig_jpg')
a = ap.parse_args()
i = a.i or (480 if a.arm == 'A0' else 472)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m = BPNet(a.arm, d=a.d, nl=a.nl, i=i).to(dev)
m.load_state_dict(torch.load(a.ckpt, map_location=dev))
m.eval()

LAB = json.load(open(a.labels))
tot = ok = 0
okv = [0, 0, 0]
buckets = {'sharp': [0, 0], 'mid': [0, 0], 'blur': [0, 0]}
with torch.no_grad():
    for r in LAB:
        if r['sys'] is None or not r.get('bbox'):
            continue
        im = np.array(Image.open(f"{a.src}/{r['file']}").convert('L'))
        H, W = im.shape
        x1, y1, x2, y2 = r['bbox']
        x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
        crop = im[y1:y2, x1:x2]
        if min(crop.shape) < 32:
            continue
        sharp = cv2.Laplacian(crop, cv2.CV_32F).var()
        x = torch.tensor(crop.astype(np.float32)[None, None] / 255.0, device=dev)
        x = torch.nn.functional.interpolate(x, size=(384, 384), mode='bilinear',
                                            align_corners=False)
        inp = torch.tensor([[12]], device=dev)
        for _ in range(14):
            lg = m(x, inp)[:, -1].argmax(-1, keepdim=True)
            inp = torch.cat([inp, lg], 1)
            if int(lg) == 11:
                break
        pred = decode(inp[0, 1:].tolist())
        parts = pred.split()
        try:
            got = [int(p) for p in parts[:3]]
        except ValueError:
            got = []
        # fixed-length format: tolerate missing groups
        got = [int(p) if p.isdigit() else -1 for p in (parts + ['', '', ''])[:3]]
        want = [r['sys'], r['dia'], r['pulse']]
        tot += 1
        good = [g == w for g, w in zip(got, want)]
        for k in range(3):
            okv[k] += good[k]
        b = 'sharp' if sharp > 150 else ('mid' if sharp > 50 else 'blur')
        buckets[b][0] += all(good)
        buckets[b][1] += 1
        ok += all(good)
print(f"real photos: {tot}")
print(f"per-value acc: sys {okv[0]/tot:.3f} dia {okv[1]/tot:.3f} pulse {okv[2]/tot:.3f}")
print(f"triple exact: {ok/tot:.3f}")
for k, (g, t) in buckets.items():
    if t:
        print(f"  triple by sharpness {k}: {g}/{t} = {g/t:.2f}")
