"""BP-GDN финальный анализ (зафиксирован ДО обучения, предрег OSF mb57c).

Первичная метрика: synval triple — жадный декодер, ПОЛНЫЙ synval (5000).
Решающее правило (Суждение A, §1 предрега): RQ1 подтверждён ⟺
 (i) все сиды A1 ≥ 0,90 И все сиды A0/A0p ≤ 0,05;
 (ii) нижняя граница 95% ДИ спаренной разности A1 − max(A0, A0p) ≥ δ=0,124
      (t(0.975, df=2)=4.303, s_d — наблюдённое, ddof=1).
Серая зона (любая рука в (0.05; 0.90)) → не подтверждён, дескриптивно.
Вторично: per-value accuracy, gap(A1) train−synval по сидам (RQ2).

Запуск на crawler: python3 bp_judge.py --data data --ckpt . --out judge.json
"""
import argparse
import json

import numpy as np
import torch

from bp_model import BPNet, decode, encode

ARMS = {'A1': 472, 'A0': 480, 'A0p': 670}
SEEDS = [42, 123, 456]
DELTA = 0.124
T975_DF2 = 4.303
HI, LO = 0.90, 0.05
MAXLEN = 14  # "255 255 255" -> 11 токенов + eos, с запасом


def load_pairs(root):
    import os
    out = []
    for f in sorted(os.listdir(root)):
        if not f.endswith('.jpg'):
            continue
        j = json.load(open(os.path.join(root, f[:-4] + '.json')))
        out.append((os.path.join(root, f), f"{j['sys']} {j['dia']} {j['pulse']}"))
    return out


def images(pairs, idx, dev):
    from PIL import Image
    arrs = []
    for j in idx:
        a = np.array(Image.open(pairs[j][0]).convert('L').resize((384, 384)))
        arrs.append(a / 255.0)
    return torch.tensor(np.stack(arrs)[:, None], dtype=torch.float32,
                        device=dev)


def greedy(model, pairs, dev, bs=64):
    """Жадное декодирование; возвращает pred-строки в порядке pairs."""
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(pairs), bs):
            idx = list(range(s, min(s + bs, len(pairs))))
            x = images(pairs, idx, dev)
            cur = torch.full((len(idx), 1), 12, dtype=torch.long, device=dev)
            done = torch.zeros(len(idx), dtype=torch.bool, device=dev)
            seqs = [[] for _ in range(len(idx))]
            for _ in range(MAXLEN):
                logits = model(x, cur)
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                for r in range(len(idx)):
                    if done[r]:
                        continue
                    t = int(nxt[r])
                    if t == 11:
                        done[r] = True
                    else:
                        seqs[r].append(t)
                cur = torch.cat([cur, nxt], dim=1)
                if bool(done.all()):
                    break
            preds.extend(decode(sq) for sq in seqs)
    return preds


def score(preds, pairs):
    """triple (полное совпадение) + per-value по трём группам."""
    def norm(s):
        return ' '.join(s.split())
    tri = 0
    pv = [0, 0, 0]
    n = len(pairs)
    for p, (_, g) in zip(preds, pairs):
        pp, gg = norm(p).split(' '), norm(g).split(' ')
        ok = pp == gg
        tri += ok
        for k in range(3):
            a = pp[k] if k < len(pp) else ''
            b = gg[k] if k < len(gg) else ''
            pv[k] += int(a == b and a != '')
    return tri / n, [v / n for v in pv]


def build(arm, seed, ckpt_dir, dev):
    m = BPNet('A0' if arm == 'A0p' else arm, d=384, nl=12, i=ARMS[arm],
              drop=0.0)
    m.load_state_dict(torch.load(f"{ckpt_dir}/bp_{arm}_s{seed}.pt",
                                 map_location=dev))
    return m.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--ckpt', default='.')
    ap.add_argument('--out', default='judge.json')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    synval = load_pairs(f"{a.data}/synval")
    train = load_pairs(f"{a.data}/train")
    assert len(synval) == 5000, f"synval={len(synval)}, ожидалось 5000"
    res = {}
    for arm in ARMS:
        for seed in SEEDS:
            torch.manual_seed(seed)  # детерминизм инициализации весов (не влияет: веса из ckpt)
            m = build(arm, seed, a.ckpt, dev)
            sv, pv = score(greedy(m, synval, dev), synval)
            row = {'synval_triple': sv, 'per_value': pv}
            if arm == 'A1':  # RQ2: gap только для A1
                tv, _ = score(greedy(m, train, dev), train)
                row['train_triple'] = tv
                row['gap'] = tv - sv
            res[f'{arm}_s{seed}'] = row
            print(f"{arm} s{seed}: synval triple {sv:.4f} per-value "
                  f"{[round(v, 4) for v in pv]}", flush=True)
            del m
            torch.cuda.empty_cache() if dev == 'cuda' else None
    # Суждение A
    a1 = [res[f'A1_s{s}']['synval_triple'] for s in SEEDS]
    a0 = [res[f'A0_s{s}']['synval_triple'] for s in SEEDS]
    a0p = [res[f'A0p_s{s}']['synval_triple'] for s in SEEDS]
    labels_ok = (all(v >= HI for v in a1)
                 and all(v <= LO for v in a0 + a0p))
    gray = any(LO < v < HI for v in a1 + a0 + a0p)
    d = np.array([a1[i] - max(a0[i], a0p[i]) for i in range(3)])
    mean_d, s_d = float(d.mean()), float(d.std(ddof=1))
    ci_lo = mean_d - T975_DF2 * s_d / np.sqrt(3)
    verdict = bool(labels_ok and ci_lo >= DELTA and not gray)
    out = {'per_run': res, 'judgment_A': {
        'labels_ok': labels_ok, 'gray_zone': gray,
        'diffs': d.tolist(), 'mean_d': mean_d, 's_d_obs': s_d,
        'ci_low': float(ci_lo), 'delta': DELTA,
        'RQ1_confirmed': verdict}}
    json.dump(out, open(a.out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out['judgment_A'], ensure_ascii=False))
    print('RQ1 CONFIRMED' if verdict else 'RQ1 NOT CONFIRMED')


if __name__ == '__main__':
    main()
