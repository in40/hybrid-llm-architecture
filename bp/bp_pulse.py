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
from bp_rows import locate

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='bp_FT2.pt')
ap.add_argument('--steps', type=int, default=3000)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--out', default='bp_PULSE.pt')
ap.add_argument('--target', default='pulse', choices=['sys', 'dia', 'pulse'])
ap.add_argument('--band', default='0.60,0.98')
ap.add_argument('--locator', action='store_true')  # valley row locator (§13)
ap.add_argument('--rowdet', action='store_true')  # кропы row-det (v3 стыковка)
ap.add_argument('--rowdet4', action='store_true')  # 4ch row-det: pulse=окно (канал 3)
ap.add_argument('--rowdet-unionwin', action='store_true')  # pulse: окно 0.60-0.98 от union строк
ap.add_argument('--pad', action='store_true')  # аспект-сохраняющий ресайз (padding)
ap.add_argument('--jitter2', action='store_true')  # сильный джиттер рамок ±20%
ap.add_argument('--ttaug', action='store_true')  # учить на всём ансамбле кропов
TTAUG_SPEC = (0.9, 1.0, 1.2, 1.4, 1.7)  # состав вертикальных стретчей (calibrated 18.12)
ap.add_argument('--rowstretch', type=float, default=1.0)  # верт. рамка строки ×N
ap.add_argument('--rowdet_ckpt', default='bp_rowdet.pt')
ap.add_argument('--persp', action='store_true')  # перспективная аугментация (v3)
a = ap.parse_args()
BLO, BHI = (float(x) for x in a.band.split(','))
ROWIDX = {'sys': 0, 'dia': 1, 'pulse': 2}

dev = 'cuda'
model = BPNet('A1', d=384, nl=12, i=472).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev))

REV = json.load(open('data/labels_reviewed.json'))
ARCH = {r['file']: r for r in json.load(open('data/labels_archive.json'))}
try:  # замороженный тест §13 никогда не участвует в тренинге полос
    FRESH = set(json.load(open('data/fresh_test.json')))
except FileNotFoundError:
    FRESH = set()

_rd_cache = {}
if a.rowdet:
    from bp_rowdet_crops import make_rowdet, predict_rows
    RD = make_rowdet(a.rowdet_ckpt, dev, n_out=4 if a.rowdet4 else 3)


def to384(c):
    """--pad: сохранить пропорции, добить фоном (стандарт OCR-pipeline);
    иначе — классический стрейч 384x384."""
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


def band_crop(fname):
    im = np.array(Image.open(f"data/orig_jpg/{fname}").convert('L'))
    H, W = im.shape
    if a.rowdet:
        if fname not in _rd_cache:
            _rd_cache[fname] = predict_rows(RD, im, dev,
                                            nch=4 if a.rowdet4 else 3)
        boxes = _rd_cache[fname]
        if boxes is None:
            return None
        if a.rowdet_unionwin and a.target == 'pulse':
            # своё окно: 0.60-0.98 от union трёх предсказанных строк
            ux1 = min(b[0] for b in boxes); uy1 = min(b[1] for b in boxes)
            ux2 = max(b[2] for b in boxes); uy2 = max(b[3] for b in boxes)
            uy1b = uy1 + 0.10 * (uy2 - uy1)  # поле сверху union
            return cv2.resize(im[int(uy1b + 0.60 * (uy2 - uy1b)):
                                  int(uy1b + 0.98 * (uy2 - uy1b)),
                                  int(ux1):int(ux2)], (384, 384))
        idx = 3 if (a.rowdet4 and a.target == 'pulse') else ROWIDX[a.target]
        x1, y1, x2, y2 = boxes[idx]
        if a.rowstretch != 1.0:  # вертикальное расширение рамки строки
            cy, hh = (y1 + y2) / 2, (y2 - y1) * a.rowstretch / 2
            y1, y2 = max(0, cy - hh), min(H, cy + hh)
        return to384(im[int(y1):int(y2), int(x1):int(x2)])
    x1, y1, x2, y2 = ARCH[fname]['bbox']
    c = im[int(y1/1000*H):int(y2/1000*H), int(x1/1000*W):int(x2/1000*W)]
    c = cv2.resize(c, (384, 384))
    if a.locator:
        k, humps = locate(c, (0, 2))  # только 0/180, как на валидации локатора
        if humps is None:
            return None
        g = np.rot90(c, k).copy()
        lo, hi = humps[ROWIDX[a.target]]
        m = int(0.10 * (hi - lo))
        return cv2.resize(g[max(0, lo - m):min(384, hi + m), :], (384, 384))
    h = c.shape[0]
    return cv2.resize(c[int(BLO * h):int(BHI * h), :], (384, 384))


def band_crops(fname):
    """--ttaug: список кропов ансамбля (стретчи 0.9..1.7 + unionwin)."""
    if not (a.ttaug and a.rowdet):
        c = band_crop(fname)
        return [c] if c is not None else []
    im = np.array(Image.open(f"data/orig_jpg/{fname}").convert('L'))
    H, W = im.shape
    if fname not in _rd_cache:
        _rd_cache[fname] = predict_rows(RD, im, dev, nch=3)
    boxes = _rd_cache[fname]
    if boxes is None:
        return []
    x1, y1, x2, y2 = boxes[ROWIDX[a.target]]
    out = []
    for s in TTAUG_SPEC:
        cy, hh = (y1 + y2) / 2, (y2 - y1) * s / 2
        out.append(to384(im[int(max(0, cy - hh)):int(min(H, cy + hh)),
                            int(x1):int(x2)]))
    ux1 = min(b[0] for b in boxes); uy1 = min(b[1] for b in boxes)
    ux2 = max(b[2] for b in boxes); uy2 = max(b[3] for b in boxes)
    uy1b = uy1 + 0.10 * (uy2 - uy1)
    out.append(to384(im[int(uy1b + 0.60 * (uy2 - uy1b)):
                        int(uy1b + 0.98 * (uy2 - uy1b)), int(ux1):int(ux2)]))
    return out


items = []
for f, rec in REV.items():
    if f in FRESH:  # замороженный тест §13 — никогда в тренинг
        continue
    if rec.get('verdict') == 'skip' or a.target not in rec:
        continue
    c = band_crop(f)
    if c is None:
        continue
    items.append({'f': f, 'crop': c, 'want': rec[a.target],
                  'crops': band_crops(f),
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
        c = rng.choice(it['crops']) if (a.ttaug and it.get('crops')) \
            else it['crop']
        if aug:
            if a.rowdet:  # джиттер краёв: имитация рыхлости бокса на чужих кадрах
                jv, jh = (.20, .10) if a.jitter2 else (.10, .05)
                h, w = c.shape
                y1 = int(h * rng.uniform(0, jv))
                y2 = h - int(h * rng.uniform(0, jv))
                x1 = int(w * rng.uniform(0, jh))
                x2 = w - int(w * rng.uniform(0, jh))
                c = c[y1:y2, x1:x2]
            if a.persp:  # лёгкий перспективный перекос (improve fresh-robustness)
                j = 14
                src = np.float32([[0, 0], [384, 0], [384, 384], [0, 384]])
                dst = np.float32([[rng.randrange(j), rng.randrange(j)],
                                  [384 - rng.randrange(j), rng.randrange(j)],
                                  [384, 384], [0, 384]])
                c = cv2.warpPerspective(
                    c, cv2.getPerspectiveTransform(src, dst), (384, 384),
                    borderMode=cv2.BORDER_REPLICATE)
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
