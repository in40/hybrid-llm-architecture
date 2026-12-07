"""A0 memorization curve (reviewer point 1): 64/128/256/512 samples,
bidir mask, lr 1e-3, 3000 steps each, bs32. Sharp cliff => stack pathology,
gradual => capacity. Print final train-subset triple per size.
"""
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/sorokin/bpwork')
import bp_train as T
from bp_model import BPNet

dev = 'cuda'
for n in (64, 128, 256, 512):
    model = BPNet('A0', d=384, nl=12, i=480).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    data = T.load_pairs('data/train', n)
    rng = random.Random(3)
    for step in range(3000):
        idx = rng.sample(range(n), min(32, n))
        x, inp, y, m = T.make_batch(data, idx, dev)
        loss = F.cross_entropy(model(x, inp)[m], y[m])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    x, inp, y, m = T.make_batch(data, list(range(min(64, n))), dev)
    tri, per = T.triple_acc(model(x, inp).detach(), y, m)
    print(f"MEMCURVE n={n}: final-loss {loss.item():.4f} "
          f"train-triple {tri:.3f} per-value {[round(p, 2) for p in per]}",
          flush=True)
    del model, opt
    torch.cuda.empty_cache()
print("CURVE_DONE")
