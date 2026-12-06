"""A0 memorization check: 64 samples, lr 1e-3, 400 steps."""
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/sorokin/bpwork')
import bp_train as T
from bp_model import BPNet

dev = 'cuda'
model = BPNet('A0', d=384, nl=12, i=480).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
train = T.load_pairs('data/train', 64)
idx = list(range(64))
for step in range(400):
    x, inp, y, m = T.make_batch(train, idx, dev)
    logits = model(x, inp)
    loss = F.cross_entropy(logits[m], y[m])
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 50 == 0 or step == 399:
        tri, per = T.triple_acc(logits.detach(), y, m)
        print(f"step {step}: loss {loss.item():.4f} triple {tri:.3f} per-value "
              f"{[round(p, 2) for p in per]}", flush=True)
