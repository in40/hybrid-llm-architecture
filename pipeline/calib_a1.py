"""
A1 calibration pilot (pre-registered: 100-200 steps, excluded from analysis).
Measures on REAL data, solo GPU: steps/hour, bytes/s throughput, VRAM peak
(allocated + reserved), analytic-vs-profiler FLOPs cross-check, and
A_log/dt_bias/beta monitoring (A1-DESIGN §8.4).

Run: python3 calib_a1.py [--steps 200] [--micro-batch 6]
"""
import argparse
import math
import time
import glob
import torch
import yaml
from tokenizers import Tokenizer

from model_backend import C0Backend, count_params
from run_c0 import BinLoader

ROOT = "/mnt/data2/c0_corpus"
ap = argparse.ArgumentParser()
ap.add_argument("--config", default=f"{ROOT}/pipeline/a1_config.yaml")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--micro-batch", type=int, default=0)
ap.add_argument("--backend", default="", help="override gdn.backend (torch|fla)")
ap.add_argument("--solver", default="", help="override gdn.solver (substitution|triangular)")
ap.add_argument("--chunk-size", type=int, default=0, help="override gdn.chunk_size")
ap.add_argument("--impl", default="", help="override gdn.impl (ref|fast)")
ap.add_argument("--compile", action="store_true", help="torch.compile the model")
ap.add_argument("--tf32-matmul", action="store_true",
                help="torch matmul allow_tf32=True (ceiling probe only)")
ap.add_argument("--log-every", type=int, default=25)
ap.add_argument("--seed", type=int, default=42, help="model-init RNG (for A/B precision runs)")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
if a.tf32_matmul:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
if a.micro_batch:
    cfg["training"]["micro_batch"] = a.micro_batch
if a.backend:
    cfg.setdefault("gdn", {})["backend"] = a.backend
if a.solver:
    cfg.setdefault("gdn", {})["solver"] = a.solver
if a.chunk_size:
    cfg.setdefault("gdn", {})["chunk_size"] = a.chunk_size
if a.impl:
    cfg.setdefault("gdn", {})["impl"] = a.impl
cfg["training"]["max_steps"] = a.steps
cfg["training"]["warmup_steps"] = 20
tok = Tokenizer.from_file(f"{ROOT}/tokenizer_50k.json")

n = count_params(cfg)
print(f"[calib] A1 params={n/1e6:.1f}M micro_batch={cfg['training']['micro_batch']}", flush=True)

# bytes per token id (for bytes/s protocol metric)
bytes_per_id = [len(tok.decode([i])) for i in range(cfg["vocab_size"])]
bpi = torch.tensor(bytes_per_id, dtype=torch.float32, device=a.device)

bins = sorted(glob.glob(f"{ROOT}/tokens/part-*.bin"))
d = cfg["data"]
loader = BinLoader(bins, d["seq_len"], d["batch_size"], 42, d["budget_tokens"])
torch.manual_seed(a.seed)  # identical init across IEEE/TF32 A/B runs
backend = C0Backend(cfg, tok, device=a.device)
if a.compile:
    backend.model = torch.compile(backend.model)
model = backend.model

# beta stats via hook on first GDN b_proj
beta_stats = {}
gdn_probe = None
def _hook(mod, inp, out):
    beta_stats["mean"] = out.sigmoid().mean().item()
    beta_stats["min"] = out.sigmoid().min().item()
    beta_stats["max"] = out.sigmoid().max().item()
for m in model.modules():
    if hasattr(m, "b_proj") and hasattr(m, "A_log"):
        m.b_proj.register_forward_hook(_hook)
        gdn_probe = m
        break

times, byte_rates = [], []
print("[calib] start", flush=True)
for step, batch in enumerate(loader):
    if step >= a.steps:
        break
    if step == 50:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss = backend.train_step(batch)
    dt = time.perf_counter() - t0
    if step >= 20:  # skip warmup/compile effects
        times.append(dt)
        nbytes = bpi[batch["input_ids"].long()].sum().item()
        byte_rates.append(nbytes / dt)
    if step % a.log_every == 0:
        if gdn_probe is not None:
            al, dtb = gdn_probe.A_log, gdn_probe.dt_bias
            print(f"[calib] step {step} loss={loss:.4f} dt={dt:.2f}s "
                  f"A_log=[{al.min():.2f},{al.max():.2f}] dt_bias=[{dtb.min():.2f},{dtb.max():.2f}] "
                  f"beta=[{beta_stats.get('min',0):.3f},{beta_stats.get('max',0):.3f}] "
                  f"mean={beta_stats.get('mean',0):.3f}", flush=True)
        else:
            print(f"[calib] step {step} loss={loss:.4f} dt={dt:.2f}s", flush=True)

sps = 3600 / (sum(times) / len(times))
bps = sum(byte_rates) / len(byte_rates)
alloc = torch.cuda.max_memory_allocated() / 2**20
resv = torch.cuda.max_memory_reserved() / 2**20
print(f"[calib] steps/hour={sps:.0f} bytes/s={bps/1e6:.1f}MB/s "
      f"VRAM peak allocated={alloc:.0f}MiB reserved={resv:.0f}MiB", flush=True)

# profiler FLOPs cross-check: fwd only, one micro-batch
from torch.utils.flop_counter import FlopCounterMode
sample = next(iter(loader))
ids = sample["input_ids"][:cfg["training"]["micro_batch"]].to(a.device)
macs = None
with FlopCounterMode(display=False) as fc:
    with torch.no_grad():
        model(ids)
flops_fwd = fc.get_total_flops()
tok_n = ids.numel()
print(f"[calib] profiler FLOPs fwd = {flops_fwd/tok_n/1e6:.1f}M/token over {tok_n} tokens", flush=True)
print("[calib] DONE", flush=True)
