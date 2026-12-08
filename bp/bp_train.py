"""BP-GDN training: A0/A1 on synthetic data, eval on synval + real archive.

Usage: python3 bp_train.py --arm A1 [--d 384 --nl 12 --i 472] [--smoke]
Loss: CE on output digit tokens (teacher forcing). Metric: per-value exact
match of decoded triple vs label on synval subset.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from bp_model import BPNet, encode

VOCAB = 13


def load_pairs(root, limit=None):
    out = []
    for f in sorted(os.listdir(root)):
        if not f.endswith('.jpg'):
            continue
        j = json.load(open(os.path.join(root, f[:-4] + '.json')))
        # natural format: real LCDs do NOT show leading zeros — target must
        # match what is drawn (zero-padded targets made pulse group impossible)
        out.append((os.path.join(root, f), f"{j['sys']} {j['dia']} {j['pulse']}"))
        if limit and len(out) >= limit:
            break
    return out


def make_batch(pairs, idx, dev):
    from PIL import Image
    imgs, tgts = [], []
    mx = 0
    for j in idx:
        p, t = pairs[j]
        a = np.array(Image.open(p).convert('L').resize((384, 384)))
        imgs.append(a / 255.0)
        e = encode(t)
        tgts.append(e)
        mx = max(mx, len(e))
    x = torch.tensor(np.stack(imgs)[:, None], dtype=torch.float32, device=dev)
    n = len(idx)
    y = torch.zeros(n, mx, dtype=torch.long, device=dev)
    m = torch.zeros(n, mx, dtype=torch.bool, device=dev)
    inp = torch.zeros(n, mx, dtype=torch.long, device=dev)
    for i, t in enumerate(tgts):
        L = len(t)
        y[i, :L] = torch.tensor(t)
        inp[i, :L] = torch.tensor([12] + t[:-1])
        m[i, :L] = True
    return x, inp, y, m


def triple_acc(logits, y, mask):
    pred = logits.argmax(-1)
    ok = 0
    pv = [0, 0, 0]
    nv = [0, 0, 0]
    for i in range(y.shape[0]):
        L = int(mask[i].sum())
        p, g = pred[i, :L].tolist(), y[i, :L].tolist()
        ok += int(p == g)
        # per-value: compare space-split groups
        def split(seq):
            vals, cur = [], []
            for t in seq:
                if t == 10:
                    vals.append(cur)
                    cur = []
                elif t != 11:
                    cur.append(t)
            vals.append(cur)
            return vals
        sp, sg = split(p), split(g)
        for k in range(min(3, len(sp), len(sg))):
            nv[k] += 1
            pv[k] += int(sp[k] == sg[k])
    tri = ok / y.shape[0]
    per = [pv[k] / max(nv[k], 1) for k in range(3)]
    return tri, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='A1')
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--nl', type=int, default=12)
    ap.add_argument('--i', type=int, default=None)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--drop', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    i = a.i or (480 if a.arm == 'A0' else 472)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.smoke:
        a.d, a.nl, a.steps = 96, 4, 60
    model = BPNet(a.arm, d=a.d, nl=a.nl, i=i, drop=a.drop).to(dev)
    torch.manual_seed(a.seed)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"arm={a.arm} params={n_par/1e6:.2f}M dev={dev}")
    train = load_pairs(f"{a.data}/train", 400 if a.smoke else None)
    val = load_pairs(f"{a.data}/synval", 200 if a.smoke else 1000)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    rng = random.Random(42)
    best = 0
    for step in range(a.steps):
        model.train()
        idx = rng.sample(range(len(train)), a.bs)
        x, inp, y, m = make_batch(train, idx, dev)
        logits = model(x, inp)
        loss = F.cross_entropy(logits[m], y[m])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == a.steps - 1:
            model.eval()
            with torch.no_grad():
                xv, inv, yv, mv = make_batch(val, list(range(min(16, len(val)))), dev)
                acc, per = triple_acc(model(xv, inv), yv, mv)
            print(f"step {step}: loss {loss.item():.3f} triple(val) {acc:.3f} "
                  f"per-value {[round(p, 2) for p in per]}",
                  flush=True)
            if acc > best and not a.smoke:
                best = acc
                base, ext = (a.out or f"bp_{a.arm}.pt").rsplit('.', 1)
                torch.save(model.state_dict(), f"{base}.best.{ext}")
    if not a.smoke:
        torch.save(model.state_dict(), a.out or f"bp_{a.arm}.pt")


if __name__ == '__main__':
    main()
