"""Decide: A0 slow-converger vs positional-embedding bottleneck.

Test 1: A0 overfit 512 samples, lr 1e-3, 3000 steps. Fits -> just slow.
Test 2: A0 full train 20k steps, lr 1e-3, pos init std 0.1. Fits -> pos was
the bottleneck (fix applies to both arms, re-register in pre-reg).
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/sorokin/bpwork')
import bp_train as T
from bp_model import BPNet

dev = 'cuda'

# --- test 1: 512-sample memorization (minibatch 32, full set as val)
model = BPNet('A0', d=384, nl=12, i=480).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
train = T.load_pairs('data/train', 512)
import random
rng = random.Random(3)
for step in range(3000):
    i = rng.sample(range(512), 32)
    x, inp, y, m = T.make_batch(train, i, dev)
    loss = F.cross_entropy(model(x, inp)[m], y[m])
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 500 == 0 or step == 2999:
        xv, iv, yv, mv = T.make_batch(train, list(range(32)), dev)
        tri, per = T.triple_acc(model(xv, iv).detach(), yv, mv)
        print(f"T1 step {step}: loss {loss.item():.4f} triple(train32) {tri:.3f}", flush=True)
del model, opt
torch.cuda.empty_cache()

# --- test 2: full data, stronger pos init
model = BPNet('A0', d=384, nl=12, i=480).to(dev)
torch.nn.init.normal_(model.pos, std=0.1)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
full = T.load_pairs('data/train')
val = T.load_pairs('data/synval', 500)
import random
rng = random.Random(7)
for step in range(20000):
    i = rng.sample(range(len(full)), 32)
    x, inp, y, m = T.make_batch(full, i, dev)
    loss = F.cross_entropy(model(x, inp)[m], y[m])
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 2000 == 0 or step == 19999:
        xv, iv, yv, mv = T.make_batch(val, list(range(32)), dev)
        tri, per = T.triple_acc(model(xv, iv).detach(), yv, mv)
        print(f"T2 step {step}: loss {loss.item():.4f} val-triple {tri:.3f} "
              f"per-value {[round(p, 2) for p in per]}", flush=True)
torch.save(model.state_dict(), 'bp_A0_pos1.pt')
print('SAVED bp_A0_pos1.pt')
