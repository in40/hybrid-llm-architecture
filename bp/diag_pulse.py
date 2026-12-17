"""Почему PULSE_RD4: holdout 0.856, e2e 0.329? Разбор первых кадров e2e."""
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image

import bp_rowdet_data as D
from bp_model import BPNet, decode
from bp_unet import UNet3

BASE = os.path.dirname(os.path.abspath(__file__))
dev = 'cuda'
rdw = UNet3(n_out=4).to(dev)
rdw.load_state_dict(torch.load('bp_rowdet4.pt', map_location=dev))
rdw.eval()
band = BPNet('A1', d=384, nl=12, i=472).to(dev)
band.load_state_dict(torch.load('bp_PULSE_RD4.pt', map_location=dev))
band.eval()
REV = json.load(open('data/labels_reviewed.json'))

hold = [f for i, f in enumerate(D.SAMPLES) if i % 5 == 0]


@torch.no_grad()
def read(crop):
    x = torch.tensor(cv2.resize(crop, (384, 384)).astype(np.float32)
                     [None, None] / 255.0, device=dev)
    inp = torch.tensor([[12]], device=dev)
    for _ in range(14):
        nxt = band(x, inp)[:, -1].argmax(-1, keepdim=True)
        inp = torch.cat([inp, nxt], 1)
        if int(nxt) == 11:
            break
    p = decode(inp[0, 1:].tolist()).split()
    try:
        return int(p[0])
    except (ValueError, IndexError):
        return -1


for f in hold[:10]:
    im = np.array(Image.open(f'data/orig_jpg/{f}').convert('L'))
    H, W = im.shape
    small = cv2.resize(im, (128, 128))
    with torch.no_grad():
        mw = torch.sigmoid(rdw(torch.tensor(
            small.astype(np.float32)[None, None] / 255,
            device=dev)))[0].cpu().numpy()
    mm = (mw[3] > 0.5).astype(np.uint8)
    if mm.sum() < 15:
        print(f, 'NO WINDOW')
        continue
    ys, xs = np.where(mm > 0)
    box = (xs.min() / 128 * W, ys.min() / 128 * H,
           xs.max() / 128 * W, ys.max() / 128 * H)
    truth = D.load_pair(f, 128, None)
    tsum = truth[1][3].sum() if truth else -1
    crop = im[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
    got = read(crop)
    print(f"{f}: box h={box[3]-box[1]:.0f}/{H} mask128={mm.sum()} "
          f"truthwin={tsum:.0f} got={got} want={REV[f]['pulse']}")
