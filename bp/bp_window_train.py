"""windowdet: отдельная 1-канальная U-Net, предсказывает pulse-окно (0.60-0.98
bbox) прямо по фото. Без интерференции строк — в отличие от 4ch row-det."""
import argparse
import random

import numpy as np
import torch
import torch.nn as nn

from bp_unet import UNet3
import bp_rowdet_data as D

ap = argparse.ArgumentParser()
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--out', default='bp_windowdet.pt')
a = ap.parse_args()

torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if dev == 'cpu':
    torch.set_num_threads(2)

model = UNet3(n_out=1).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
bce = nn.BCEWithLogitsLoss()
train = [f for i, f in enumerate(D.SAMPLES) if i % 5]
print('train', len(train), 'device', dev, flush=True)


def dice(logits, tgt):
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
            p = D.load_pair(f, 128, rng)
            if p is None:
                continue
            im, mk = p
            xs.append(im.astype(np.float32) / 255)
            ms.append(mk[3])  # только канал окна
        if not xs:
            continue
        X = torch.tensor(np.array(xs)[:, None], device=dev)
        M = torch.tensor(np.array(ms)[:, None], device=dev)
        logits = model(X)
        loss = bce(logits, M) + dice(logits, M)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
        nb += 1
    if ep % 10 == 0 or ep == a.epochs - 1:
        print(f'epoch {ep}: loss {tot / max(1, nb):.4f}', flush=True)

torch.save(model.state_dict(), a.out)
print('SAVED', a.out)
