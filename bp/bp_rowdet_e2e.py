"""End-to-end: row-det -> строки -> полосные модели. Держит ли accuracy
против базовой цепочки bbox+локатор (0.617/0.732/0.843 на этом же holdout).
Pulse: из 3 строк собираем bbox (union+поле) -> окно 0.60-0.98 -> PULSE_F."""
import json
import os
from collections import Counter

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
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--sys', default='bp_SYS_L.pt')
ap.add_argument('--dia', default='bp_DIA_L.pt')
ap.add_argument('--pulse', default='bp_PULSE_F.pt')
ap.add_argument('--pulse-row', action='store_true')  # pulse = строка 2, не окно
ap.add_argument('--pulse-window', action='store_true')  # pulse = 4-й канал (окно)
ap.add_argument('--pulse-unionwin', action='store_true')  # pulse: окно от union строк
ap.add_argument('--pad', action='store_true')  # аспект-сохраняющий ресайз
ap.add_argument('--pulse-tta', action='store_true')  # голосование кропов pulse
ap.add_argument('--rowdet', default='bp_rowdet.pt')
ap.add_argument('--rowdet-win', default='')  # отдельная модель для окна (канал 3)
ap.add_argument('--pulse-stretch', type=float, default=1.0)  # верт. ×N для строки
a = ap.parse_args()

rd = UNet3(n_out=4 if (a.pulse_window and not a.rowdet_win) else 3).to(dev)
rd.load_state_dict(torch.load(os.path.join(BASE, a.rowdet), map_location=dev))
rd.eval()
rdw, wch = None, 3
if a.rowdet_win:
    sd = torch.load(os.path.join(BASE, a.rowdet_win), map_location=dev)
    n_out = sd['head.weight'].shape[0]
    wch = 0 if n_out == 1 else 3  # 1ch windowdet или 4-й канал rowdet4
    rdw = UNet3(n_out=n_out).to(dev)
    rdw.load_state_dict(sd)
    rdw.eval()


def band(ckpt):
    m = BPNet('A1', d=384, nl=12, i=472).to(dev)
    m.load_state_dict(torch.load(os.path.join(BASE, ckpt), map_location=dev))
    m.eval()
    return m


M = {'sys': band(a.sys), 'dia': band(a.dia), 'pulse': band(a.pulse)}
REV = json.load(open(os.path.join(BASE, 'data/labels_reviewed.json')))


def to384(c):
    if not a.pad:
        return cv2.resize(c, (384, 384))
    h, w = c.shape
    s = 384 / max(h, w)
    nh, nw = max(1, int(h * s)), max(1, int(w * s))
    r = cv2.resize(c, (nw, nh))
    out = np.full((384, 384), int(np.median(r)), np.uint8)
    y0, x0 = (384 - nh) // 2, (384 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


@torch.no_grad()
def read(m, crop):
    x = torch.tensor(to384(crop).astype(np.float32)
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
    xt = torch.tensor(small.astype(np.float32)[None, None] / 255, device=dev)

    def mask_boxes(msrc, ch):
        mm = (msrc[ch] > 0.5).astype(np.uint8)
        if mm.sum() < 15:
            return None
        ys, xs = np.where(mm > 0)
        return (xs.min() / SIZE * W, ys.min() / SIZE * H,
                xs.max() / SIZE * W, ys.max() / SIZE * H)

    with torch.no_grad():
        m = torch.sigmoid(rd(xt)).cpu().numpy()[0]
    b_sys, b_dia = mask_boxes(m, 0), mask_boxes(m, 1)
    if a.pulse_window:
        src = rdw if rdw is not None else rd
        with torch.no_grad():
            mw = torch.sigmoid(src(xt)).cpu().numpy()[0]
        b_pulse = mask_boxes(mw, wch if rdw is not None else 3)
    else:
        b_pulse = mask_boxes(m, 2)
    if b_sys is None or b_dia is None or b_pulse is None:
        n += 1
        continue
    trio = (b_sys, b_dia, b_pulse)
    ux1 = min(b[0] for b in trio); uy1 = min(b[1] for b in trio)
    ux2 = max(b[2] for b in trio); uy2 = max(b[3] for b in trio)

    def unionwin():
        uy1b = uy1 + 0.10 * (uy2 - uy1)
        return im[int(uy1b + 0.60 * (uy2 - uy1b)):
                   int(uy1b + 0.98 * (uy2 - uy1b)), int(ux1):int(ux2)]

    def rowcrop(box, stretch=1.0):
        x1, y1, x2, y2 = box
        if stretch != 1.0:
            cy, hh = (y1 + y2) / 2, (y2 - y1) * stretch / 2
            y1, y2 = max(0, cy - hh), min(H, cy + hh)
        return im[int(y1):int(y2), int(x1):int(x2)]

    for key, box in (('sys', b_sys), ('dia', b_dia), ('pulse', b_pulse)):
        if key != 'pulse':
            crop = rowcrop(box)
        elif a.pulse_window:
            crop = rowcrop(box)  # box уже предсказанное окно
        elif a.pulse_unionwin:
            crop = unionwin()
        elif a.pulse_tta:
            crops = [rowcrop(box), rowcrop(box, 1.4), unionwin()]
            votes = Counter(read(M['pulse'], c) for c in crops if c.size)
            crop = None
            got = votes.most_common(1)[0][0] if votes else -1
            ok['pulse'] += got == rec['pulse']
            continue
        else:
            crop = rowcrop(box)
        if crop.size == 0:
            continue
        ok[key] += read(M[key], crop) == rec[key]
    n += 1

print(f"E2E n={n}: sys {ok['sys']/n:.3f} dia {ok['dia']/n:.3f} "
      f"pulse {ok['pulse']/n:.3f}")
print("E2E_DONE")
