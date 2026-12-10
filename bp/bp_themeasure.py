"""Pre-measure суждения B (§6.2): RAM-пик и латентность A0/A0p/A1 на
основных конфигурациях со random-init (веса не влияют на профиль).
Выход: JSON с RAM-пиком (МБ), prefill/decode мс (медиана 20 повторов),
относительные Δ A1 vs A0/A0p — из них фиксируются W, V до предрега."""
import json
import time

import torch

from bp_model import BPNet

dev = 'cuda'
out = {}
for tag, arm, i in (('A0', 'A0', 480), ('A0p', 'A0', 670), ('A1', 'A1', 472)):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = BPNet(arm, d=384, nl=12, i=i).to(dev).eval()
    x = torch.rand(1, 1, 384, 384, device=dev)
    inp = torch.full((1, 12), 12, dtype=torch.long, device=dev)
    with torch.no_grad():
        m(x, inp)  # warmup
        torch.cuda.synchronize()
        pre, dec = [], []
        for _ in range(20):
            t0 = time.perf_counter()
            m(x, inp)
            torch.cuda.synchronize()
            pre.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            seq = inp.clone()
            for _ in range(14):
                nxt = m(x, seq)[:, -1].argmax(-1, keepdim=True)
                seq = torch.cat([seq, nxt], 1)
                if int(nxt) == 11:
                    break
            torch.cuda.synchronize()
            dec.append((time.perf_counter() - t0) * 1e3)
    out[tag] = {'ram_peak_mb': round(torch.cuda.max_memory_allocated() / 2**20),
                'prefill_ms': round(sorted(pre)[10], 2),
                'decode_ms': round(sorted(dec)[10], 2)}
    del m
print(json.dumps(out, indent=1))
base = out['A0']
print('delta A1 vs A0: RAM %+.1f%%, prefill %+.1f%%, decode %+.1f%%' % (
    100 * (out['A1']['ram_peak_mb'] / base['ram_peak_mb'] - 1),
    100 * (out['A1']['prefill_ms'] / base['prefill_ms'] - 1),
    100 * (out['A1']['decode_ms'] / base['decode_ms'] - 1)))
json.dump(out, open('themeasure_B.json', 'w'), indent=1)
print('PHEMEASURE_DONE')
