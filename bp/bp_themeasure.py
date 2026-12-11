"""Pre-measure B (§6.2/§7): RAM-пик и латентность A0/A0p/A1, random-init.
Протокол §7: соло (vllm остановлен), ABAB-чередование рук, медиана.
5 раундов × (A0, A0p, A1), внутри руки 12 повторов; финал — медиана по всем
повторам руки. Выход: themeasure_B.json + дельты."""
import json
import time

import torch

from bp_model import BPNet

dev = 'cuda'
ARMS = (('A0', 'A0', 480), ('A0p', 'A0', 670), ('A1', 'A1', 472))
ROUNDS = 5
REPS = 12

models = {}
for tag, arm, i in ARMS:
    m = BPNet(arm, d=384, nl=12, i=i).to(dev).eval()
    models[tag] = m
x = torch.rand(1, 1, 384, 384, device=dev)
inp = torch.tensor([[12]], dtype=torch.long, device=dev)

samples = {t: {'ram': [], 'pre': [], 'dec': []} for t, _, _ in ARMS}
for rnd in range(ROUNDS):
    order = ARMS if rnd % 2 == 0 else ARMS[::-1]  # ABAB / BABA
    for tag, _, _ in order:
        m = models[tag]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            m(x, inp)  # warmup
            torch.cuda.synchronize()
            samples[tag]['ram'].append(
                torch.cuda.max_memory_allocated() / 2**20)
            pre, dec = [], []
            for _ in range(REPS):
                t0 = time.perf_counter()
                m(x, inp)
                torch.cuda.synchronize()
                pre.append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter()
                seq = inp.clone()
                for _ in range(13):  # pos-таблица: 576 img + 14 text max
                    nxt = m(x, seq)[:, -1].argmax(-1, keepdim=True)
                    seq = torch.cat([seq, nxt], 1)
                    if int(nxt) == 11:
                        break
                torch.cuda.synchronize()
                dec.append((time.perf_counter() - t0) * 1e3)
        samples[tag]['pre'] += pre
        samples[tag]['dec'] += dec

out = {}
for tag, _, _ in ARMS:
    s = samples[tag]
    med = lambda v: round(sorted(v)[len(v) // 2], 2)  # noqa: E731
    out[tag] = {'ram_peak_mb': med(s['ram']), 'prefill_ms': med(s['pre']),
                'decode_ms': med(s['dec']),
                'n': {'ram': len(s['ram']), 'pre': len(s['pre']),
                      'dec': len(s['dec'])}}
base = out['A0']
print(json.dumps(out, indent=1))
print('delta A1 vs A0: RAM %+.1f%%, prefill %+.1f%%, decode %+.1f%%' % (
    100 * (out['A1']['ram_peak_mb'] / base['ram_peak_mb'] - 1),
    100 * (out['A1']['prefill_ms'] / base['prefill_ms'] - 1),
    100 * (out['A1']['decode_ms'] / base['decode_ms'] - 1)))
json.dump(out, open('themeasure_B.json', 'w'), indent=1)
print('PHEMEASURE_DONE')
