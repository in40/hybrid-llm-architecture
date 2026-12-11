"""A0p control for §13: fine-tune A0p (i=670) from its synthetic ckpt on the
same dev-real split as bp_finetune (frozen protocol). Question: does a
fine-tuned dense arm generalize to real photos? Batch-4 (fresh_test) excluded
from training — it is the frozen §13 test."""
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
ap.add_argument('--ckpt', default='bp_A0p_120k.pt')
ap.add_argument('--steps', type=int, default=1500)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--out', default='bp_A0p_FT.pt')
a = ap.parse_args()

dev = 'cuda'
model = BPNet('A0', d=384, nl=12, i=670).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev))
model.eval()

REV = json.load(open('data/labels_reviewed.json'))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}
try:
    FRESH = set(json.load(open('data/fresh_test.json')))
except FileNotFoundError:
    FRESH = set()


def bbox_crop(fname):
    im = np.array(Image.open(f"data/orig_jpg/{fname}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = ARCH[fname]['bbox']
    x1, y1, x2, y2 = int(x1/1000*W), int(y1/1000*H), int(x2/1000*W), int(y2/1000*H)
    return cv2.resize(im[y1:y2, x1:x2], (384, 384))


@torch.no_grad()
def decode_ll(x):
    inp = torch.tensor([[12]], device=dev)
    for _ in range(14):
        lg = model(x, inp)[:, -1]
        nxt = lg.argmax(-1, keepdim=True)
        inp = torch.cat([inp, nxt], 1)
        if int(nxt) == 11:
            break
    return inp[0, 1:].tolist()


def to_tensor(c):
    return torch.tensor(c.astype(np.float32)[None, None] / 255.0, device=dev)


items = []
for f, rec in REV.items():
    if f in FRESH:  # замороженный тест §13 — никогда в тренинг
        continue
    if rec.get('verdict') == 'skip' or 'sys' not in rec:
        continue
    base = bbox_crop(f)
    want = [rec['sys'], rec['dia'], rec['pulse']]
    items.append({'f': f, 'crop': base, 'want': want,
                  'sharp': cv2.Laplacian(base, cv2.CV_32F).var()})
print(f"verified (dev, batch4 excluded)={len(items)}")

items.sort(key=lambda it: -it['sharp'])
hold = items[::5]
train = [it for i, it in enumerate(items) if i % 5]
print(f"train {len(train)} / holdout {len(hold)}")

rng = random.Random(11)


def batch(sub, aug):
    xs, ys = [], []
    for it in sub:
        c = it['crop']
        if aug:
            c = np.rot90(c, rng.randrange(4)).copy()
            s = rng.uniform(0.88, 1.0)
            c = cv2.warpAffine(c, cv2.getRotationMatrix2D(
                (192, 192), rng.uniform(-4, 4), s), (384, 384),
                borderMode=cv2.BORDER_REPLICATE)
            c = np.clip(c.astype(np.float32) * rng.uniform(0.8, 1.2)
                        + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        xs.append(to_tensor(c))
        w = it['want']
        ys.append(encode(f"{w[0]} {w[1]} {w[2]}"))
    L = max(len(y) for y in ys) + 1
    X = torch.stack([t[0] for t in xs])
    Y = torch.zeros(len(ys), L, dtype=torch.long)
    M = torch.zeros(len(ys), L, dtype=torch.bool)
    for j, y in enumerate(ys):
        Y[j, :len(y)] = torch.tensor(y)
        M[j, :len(y)] = True
    return X.to(dev), Y.to(dev), M.to(dev)


for p in model.parameters():
    p.requires_grad_(True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
warm = 50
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
    if step % 100 == 0 or step == a.steps - 1:
        tri, _ = T.triple_acc(logits.detach(), Y, M)
        print(f"step {step}: loss {loss.item():.4f} train-triple {tri:.3f}",
              flush=True)
torch.save(model.state_dict(), a.out)
print(f"SAVED {a.out}")

model.eval()
ok = [0, 0, 0]
tri = 0
with torch.no_grad():
    for it in hold:
        x = to_tensor(it['crop'])
        toks = decode_ll(x)
        parts = decode(toks).split()
        try:
            got = [int(p) for p in parts[:3]]
        except ValueError:
            got = [-1, -1, -1]
        for j in range(3):
            ok[j] += got[j] == it['want'][j]
        tri += got == it['want']
n = len(hold)
print(f"A0P HOLDOUT n={n}: per-value sys {ok[0]/n:.3f} dia {ok[1]/n:.3f} "
      f"pulse {ok[2]/n:.3f}  triple {tri/n:.3f}")
print("DONE")
