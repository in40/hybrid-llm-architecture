"""A0 bidirectional-image memorization check: 512 samples, 3000 steps."""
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
train = T.load_pairs('data/train', 512)
rng = random.Random(3)
for step in range(3000):
    i = rng.sample(range(512), 32)
    x, inp, y, m = T.make_batch(train, i, dev)
    loss = F.cross_entropy(model(x, inp)[m], y[m])
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 300 == 0 or step == 2999:
        xv, iv, yv, mv = T.make_batch(train, list(range(64)), dev)
        tri, per = T.triple_acc(model(xv, iv).detach(), yv, mv)
        print(f"step {step}: loss {loss.item():.4f} triple(train64) {tri:.3f}",
              flush=True)
