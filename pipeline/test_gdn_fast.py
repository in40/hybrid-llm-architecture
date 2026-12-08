"""Correctness: gdn_fast.chunked_fast vs gdn.chunked(triangular). fp32 CPU."""
import sys
import torch

sys.path.insert(0, "/mnt/data2/c0_corpus/pipeline")
from gdn import chunked
from gdn_fast import chunked_fast

torch.manual_seed(0)
B, h, T, dk, dv, C = 1, 6, 256, 96, 192, 64

def make():
    q = torch.nn.functional.normalize(torch.randn(B, h, T, dk), dim=-1, eps=1e-6)
    k = torch.nn.functional.normalize(torch.randn(B, h, T, dk), dim=-1, eps=1e-6)
    v = torch.randn(B, h, T, dv)
    beta = torch.rand(B, h, T).sigmoid()
    g = -torch.rand(B, h, T).relu() * 0.05          # negative decay, as in model
    return q, k, v, beta, g

def run(fn, args):
    xs = [t.clone().requires_grad_(True) for t in args]
    o = fn(*xs)
    loss = (o ** 2).mean()
    loss.backward()
    grads = [t.grad.clone() for t in xs]
    return o.detach(), loss.item(), grads

args = make()
o1, l1, g1 = run(lambda *a: chunked(*a, chunk_size=C, solver="triangular"), args)
o2, l2, g2 = run(chunked_fast, args)

rel_o = ((o1 - o2).norm() / o1.norm()).item()
print(f"loss ref={l1:.8f} fast={l2:.8f} d={abs(l1-l2):.2e}")
print(f"forward rel-err: {rel_o:.2e}")
names = ["q", "k", "v", "beta", "g"]
worst = 0.0
for n, a, b in zip(names, g1, g2):
    r = ((a - b).norm() / a.norm()).item()
    worst = max(worst, r)
    print(f"grad {n:5s} rel-err: {r:.2e}")
ok = rel_o < 1e-5 and worst < 1e-4
print("VERDICT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
