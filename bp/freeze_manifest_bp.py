"""Freeze manifest: merkle root over sorted per-file sha256 for train/synval
+ aug_config + render code. Writes manifest.json (replaces empty file)."""
import hashlib
import json
import os


def file_hash(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def merkle(paths):
    hs = [file_hash(p) for p in paths]
    while len(hs) > 1:
        hs = [hashlib.sha256((hs[i] + hs[i + 1]).encode()).hexdigest()
              for i in range(0, len(hs) - 1, 2)] + \
             ([hs[-1]] if len(hs) % 2 else [])
    return hs[0]


out = {}
for name, d in (('train', 'data/train'), ('synval', 'data/synval')):
    fs = sorted(os.path.join(d, f) for f in os.listdir(d))
    out[name] = {'files': len(fs), 'merkle': merkle(fs)}
for f in ('aug_config.json', 'bp_render2.py', 'bp_config.py', 'bp_rows.py',
          'bp_model.py', 'bp_train.py'):
    if os.path.exists(f):
        out[f] = file_hash(f)
json.dump(out, open('manifest.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
