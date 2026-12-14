"""End-to-end: row-det -> строки -> полосные модели. Держит ли accuracy
против базовой цепочки bbox+локатор (0.617/0.732/0.843 на этом же holdout).
Pulse: из 3 строк собираем bbox (union+поле) -> окно 0.60-0.98 -> PULSE_F."""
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
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
SIZE = 128

rd = UNet3().to(dev)
rd.load_state_dict(torch.load(os.path.join(BASE, 'bp_rowdet.pt'), map_location=dev))
rd.eval()


def band(ckpt):
    m = BPNet('A1', d=384, nl=12, i=472).to(dev)
    m.load_state_dict(torch.load(os.path.join(BASE, ckpt), map_location=dev))
    m.eval()
    return m


M = {'sys': band('bp_SYS_L.pt'), 'dia': band('bp_DIA_L.pt'),
     'pulse': band('bp_PULSE_F.pt')}
REV = json.load(open(os.path.join(BASE, 'data/labels_reviewed.json')))


@torch.no_grad()
def read(m, crop):
    x = torch.tensor(cv2.resize(crop, (384, 384)).astype(np.float32)
                     [None, None] / 255.0, device=dev)
    inp = torch.tensor([[12]], device=dev)
    for _ in range(14):
        nxt = m(x, inp)[:, -1].argmax(-1, keepdim=True)
        inp = torch.cat([inp, nxt], 1)
        if int(nxt) == 11:
            break
    p = decode(inp[0, 1:].tolist()).split()
    try:
        return int(p[0])
    except (ValueError, IndexError):
        return -1


hold = [f for i, f in enumerate(D.SAMPLES) if i % 5 == 0]  # НЕ train-фреймы
ok = {'sys': 0, 'dia': 0, 'pulse': 0}
n = 0
for f in hold:
    rec = REV[f]
    im = np.array(Image.open(os.path.join(BASE, 'data/orig_jpg', f))
                  .convert('L'))
    H, W = im.shape
    small = cv2.resize(im, (SIZE, SIZE))
    with torch.no_grad():
        m = torch.sigmoid(rd(torch.tensor(
            small.astype(np.float32)[None, None] / 255,
            device=dev))).cpu().numpy()[0]
    boxes = []
    for ch in range(3):
        mm = (m[ch] > 0.5).astype(np.uint8)
        if mm.sum() < 15:
            boxes.append(None)
            continue
        ys, xs = np.where(mm > 0)
        boxes.append((xs.min() / SIZE * W, ys.min() / SIZE * H,
                      xs.max() / SIZE * W, ys.max() / SIZE * H))
    if any(b is None for b in boxes):
        n += 1
        continue
    for j, key in enumerate(('sys', 'dia', 'pulse')):
        x1, y1, x2, y2 = boxes[j]
        crop = im[int(y1):int(y2), int(x1):int(x2)]
        if key == 'pulse':  # PULSE_F учтён окном от union-bbox
            ux1 = min(b[0] for b in boxes); uy1 = min(b[1] for b in boxes)
            ux2 = max(b[2] for b in boxes); uy2 = max(b[3] for b in boxes)
            pad = 0.1 * (uy2 - uy1)
            uy1 = max(0, uy1 - pad)
            uy2 = min(H, uy2 + pad)
            crop = im[int(uy1 + 0.60 * (uy2 - uy1)):int(uy1 + 0.98 * (uy2 - uy1)),
                      int(ux1):int(ux2)]
        if crop.size == 0:
            continue
        ok[key] += read(M[key], crop) == rec[key]
    n += 1

print(f"E2E n={n}: sys {ok['sys']/n:.3f} dia {ok['dia']/n:.3f} "
      f"pulse {ok['pulse']/n:.3f}")
print("E2E_DONE")
