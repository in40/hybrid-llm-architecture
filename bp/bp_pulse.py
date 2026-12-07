"""Two-stage pulse reader: crop the pulse band (bottom of screen), upscale
to full 384, fine-tune FT2 to read ONLY the pulse number. Same split as
bp_finetune (sharpness sort, every 5th = holdout) for comparability.
"""
import argparse
import json
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import bp_train as T
from bp_model import BPNet, decode, encode

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='bp_FT2.pt')
ap.add_argument('--steps', type=int, default=3000)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--out', default='bp_PULSE.pt')
ap.add_argument('--target', default='pulse', choices=['sys', 'dia', 'pulse'])
ap.add_argument('--band', default='0.60,0.98')
a = ap.parse_args()
BLO, BHI = (float(x) for x in a.band.split(','))

dev = 'cuda'
model = BPNet('A1', d=384, nl=12, i=472).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev))

REV = json.load(open('data/labels_reviewed.json'))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}


def band_crop(fname):
    im = np.array(Image.open(f"data/orig_jpg/{fname}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = ARCH[fname]['bbox']
    x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
    h = y2 - y1
    band = im[int(y1 + BLO * h): int(y1 + BHI * h), x1:x2]
    return cv2.resize(band, (384, 384))


items = []
for f, rec in REV.items():
    if rec.get('verdict') == 'skip' or a.target not in rec:
        continue
    c = band_crop(f)
    items.append({'f': f, 'crop': c, 'want': rec[a.target],
                  'sharp': cv2.Laplacian(c, cv2.CV_32F).var()})
items.sort(key=lambda it: -it['sharp'])
hold = items[::5]
train = [it for i, it in enumerate(items) if i % 5]
print(f"pulse band: train {len(train)} / holdout {len(hold)}")

rng = random.Random(11)


def to_t(c):
    return torch.tensor(c.astype(np.float32)[None] / 255.0, device=dev)


def batch(sub, aug):
    xs, ys = [], []
    for it in sub:
        c = it['crop']
        if aug:
            c = np.rot90(c, rng.randrange(4)).copy()
            s = rng.uniform(0.9, 1.0)
            c = cv2.warpAffine(c, cv2.getRotationMatrix2D(
                (192, 192), rng.uniform(-4, 4), s), (384, 384),
                borderMode=cv2.BORDER_REPLICATE)
            c = np.clip(c.astype(np.float32) * rng.uniform(0.8, 1.2)
                        + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        xs.append(to_t(c))
        ys.append(encode(str(it['want'])))
    L = max(len(y) for y in ys) + 1
    X = torch.stack(xs).to(dev)
    Y = torch.zeros(len(ys), L, dtype=torch.long)
    M = torch.zeros(len(ys), L, dtype=torch.bool)
    for j, y in enumerate(ys):
        Y[j, :len(y)] = torch.tensor(y)
        M[j, :len(y)] = True
    return X, Y.to(dev), M.to(dev)


opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
warm = 100
for step in range(a.steps):
    for g in opt.param_groups:
        g['lr'] = a.lr * min(1.0, (step + 1) / warm) * \
            0.5 * (1 + np.cos(np.pi * step / a.steps))
    pick = rng.sample(train, min(a.bs, len(train)))
    X, Y, M = batch(pick, aug=True)
    inp = torch.cat([torch.full((Y.shape[0], 1), 12, dtype=torch.long, device=dev),
                     Y[:, :-1]], 1)
    logits = model(X, inp)
    loss = F.cross_entropy(logits[M], Y[M])
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 250 == 0 or step == a.steps - 1:
        tri, _ = T.triple_acc(logits.detach(), Y, M)
        print(f"step {step}: loss {loss.item():.4f} train-acc {tri:.3f}", flush=True)
torch.save(model.state_dict(), a.out)
print(f"SAVED {a.out}")

model.eval()
ok = 0
with torch.no_grad():
    for it in hold:
        x = to_t(it['crop'])[None]
        inp = torch.tensor([[12]], device=dev)
        for _ in range(6):
            nxt = model(x, inp)[:, -1].argmax(-1, keepdim=True)
            inp = torch.cat([inp, nxt], 1)
            if int(nxt) == 11:
                break
        parts = decode(inp[0, 1:].tolist()).split()
        try:
            got = int(parts[0])
        except (ValueError, IndexError):
            got = -1
        ok += got == it['want']
print(f"BAND HOLDOUT n={len(hold)}: acc {ok/len(hold):.3f}")
print("DONE")
