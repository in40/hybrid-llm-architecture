"""Generate frozen datasets: 10k train + 5k synthetic-val (disjoint seeds).

Parallel across cores; writes data/train/, data/synval/ + manifest.json
(sha256 per file + aggregate + renderer/config hashes).
"""
import hashlib
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
from PIL import Image

import bp_render2 as R


def one(args):
    seed, out = args
    rr = __import__('random').Random(seed)
    s, d, p = (R.sample_value(rr, k) for k in ("sys", "dia", "pulse"))
    img = R.render_device(s, d, p, rr)
    crop = R.screen_crop(img, rr)
    a = R.augment(np.array(crop), rr)
    fn = f"{out}/{seed}.jpg"
    Image.fromarray(a).save(fn, quality=rr.randint(70, 88))
    json.dump({"sys": s, "dia": d, "pulse": p}, open(f"{out}/{seed}.json", "w"))
    return fn


def main():
    os.makedirs('data/train', exist_ok=True)
    os.makedirs('data/synval', exist_ok=True)
    jobs = [(s, 'data/train') for s in range(1000, 11000)]
    jobs += [(s, 'data/synval') for s in range(90000, 95000)]
    ncpu = os.cpu_count() or 4
    with Pool(ncpu) as pool:
        for i, _ in enumerate(pool.imap_unordered(one, jobs, chunksize=20)):
            if i % 500 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    # manifest
    man = {'renderer_sha256': hashlib.sha256(open('bp_render2.py', 'rb').read()).hexdigest(),
           'config_sha256': hashlib.sha256(open('aug_config.json', 'rb').read()).hexdigest(),
           'sets': {}}
    for name, d, lo, hi in (('train', 'data/train', 1000, 11000),
                            ('synval', 'data/synval', 90000, 95000)):
        files = sorted(os.listdir(d))
        agg = hashlib.sha256()
        for f in files:
            agg.update(hashlib.sha256(open(os.path.join(d, f), 'rb').read()).digest())
        man['sets'][name] = {'n': len([f for f in files if f.endswith('.jpg')]),
                             'seed_range': [lo, hi], 'aggregate_sha256': agg.hexdigest()}
    json.dump(man, open('data/manifest.json', 'w'), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == '__main__':
    main()
