"""Оценка row-detector на замороженном holdout (кадры не из train).
Метрики: доля кадров с 3 найденными строками + медианный IoU каждой строки
против псевдо-метки (bbox+локатор). Цель: >95% кадров, IoU>0.7."""
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image

import bp_rowdet_data as D
from bp_unet import UNet3

BASE = os.path.dirname(os.path.abspath(__file__))
SIZE = 128
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model = UNet3(n_out=4).to(dev)
model.load_state_dict(torch.load(os.path.join(BASE, 'bp_rowdet.pt'),
                                 map_location=dev))
model.eval()

hold = [f for i, f in enumerate(D.SAMPLES) if i % 5 == 0]  # НЕ train-фреймы
print(f'holdout n={len(hold)}')


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw, ih = max(0, ax2 - bx1), max(0, ay2 - by1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1)


full, ious = 0, []
for f in hold:
    r = D._row_boxes(f, D.ARCH_IDX[f])
    if r is None:
        continue
    rows, (im, H, W) = r
    small = cv2.resize(im, (SIZE, SIZE))
    with torch.no_grad():
        m = torch.sigmoid(model(torch.tensor(
            small.astype(np.float32)[None, None] / 255,
            device=dev))).cpu().numpy()[0]
    got = []
    for ch in range(3):
        mm = (m[ch] > 0.5).astype(np.uint8)
        if mm.sum() < 15:
            got.append(None)
            continue
        ys, xs = np.where(mm > 0)
        got.append((xs.min() / SIZE * W, ys.min() / SIZE * H,
                    xs.max() / SIZE * W, ys.max() / SIZE * H))
    if all(g is not None for g in got):
        full += 1
        for g, want in zip(got, rows):
            ious.append(box_iou(g, want))

arr = np.array(ious) if ious else np.array([0.0])
print(f'кадры с 3 строками: {full}/{len(hold)} ({full/len(hold):.1%})')
print(f'медианный IoU строки: {np.median(arr):.3f}, IoU>0.7: {(arr>0.7).mean():.1%}')
