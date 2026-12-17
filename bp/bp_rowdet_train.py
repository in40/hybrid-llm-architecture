"""Тренировка row-detector: U-Net 3 канала (sys/dia/pulse строки).
device=auto (cuda на crawler, cpu локально). Ничего не запускаем вне окна."""
import argparse
import random

import numpy as np
import torch
import torch.nn as nn

from bp_unet import UNet3
import bp_rowdet_data as D

ap = argparse.ArgumentParser()
ap.add_argument('--epochs', type=int, default=30)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--size', type=int, default=128)
ap.add_argument('--out', default='bp_rowdet.pt')
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
a = ap.parse_args()

torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
if a.device == 'cpu':
    torch.set_num_threads(2)
dev = a.device

model = UNet3(n_out=4).to(dev)
print('params', sum(p.numel() for p in model.parameters()), 'device', dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
bce = nn.BCEWithLogitsLoss()

train = [f for i, f in enumerate(D.SAMPLES) if i % 5]
print(f'train {len(train)} / holdout {len(D.SAMPLES) - len(train)}')


def dice_loss(logits, tgt):
    p = torch.sigmoid(logits)
    inter = (p * tgt).sum((2, 3))
    return (1 - (2 * inter + 1) / (p.sum((2, 3)) + tgt.sum((2, 3)) + 1)).mean()


for ep in range(a.epochs):
    random.shuffle(train)
    tot, nb = 0.0, 0
    for i in range(0, len(train) - a.bs + 1, a.bs):
        xs, ms = [], []
        rng = random.Random(ep * 1000 + i)
        for f in train[i:i + a.bs]:
            p = D.load_pair(f, a.size, rng)
            if p is None:
                continue
            im, mk = p
            xs.append(im.astype(np.float32) / 255)
            ms.append(mk)
        if not xs:
            continue
        X = torch.tensor(np.array(xs)[:, None], device=dev)
        M = torch.tensor(np.array(ms), device=dev)
        logits = model(X)
        loss = bce(logits, M) + dice_loss(logits, M)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
        nb += 1
    if ep % 5 == 0 or ep == a.epochs - 1:
        print(f'epoch {ep}: loss {tot / max(1, nb):.4f}', flush=True)

torch.save(model.state_dict(), a.out)
print('SAVED', a.out)
