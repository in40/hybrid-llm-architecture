"""Two diagnostics:
1) eval_syn: run eval_real-style greedy decode on SYNVAL images (no bbox crop).
   If acc high -> decode/preproc fine, problem is real-vs-syn appearance.
2) dump model-input montage: real crops resized 384 vs synval, side by side.
"""
import json
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/home/sorokin/bpwork')
from bp_model import BPNet, decode

dev = 'cuda'
m = BPNet('A1', d=384, nl=12, i=472).to(dev)
m.load_state_dict(torch.load('bp_A1q.pt', map_location=dev))
m.eval()


def predict(arr):
    x = torch.tensor(arr.astype(np.float32)[None, None] / 255.0, device=dev)
    with torch.no_grad():
        inp = torch.tensor([[12]], device=dev)
        for _ in range(14):
            lg = m(x, inp)[:, -1].argmax(-1, keepdim=True)
            inp = torch.cat([inp, lg], 1)
            if int(lg) == 11:
                break
    return decode(inp[0, 1:].tolist())


# 1) synval through same decode path
ok = 0
n = 0
for seed in range(90000, 90200):
    img = Image.open(f'data/synval/{seed}.jpg').convert('L')
    lab = json.load(open(f'data/synval/{seed}.json'))
    pred = predict(np.array(img))
    want = f"{lab['sys']} {lab['dia']} {lab['pulse']}"
    ok += int(pred.strip() == want)
    n += 1
print(f"synval triple via eval-decode: {ok}/{n}")

# 2) montage: real model-input vs synval
LAB = json.load(open('data/labels_archive.json'))
rows = [r for r in LAB if r['sys'] and r.get('bbox')][:6]
sheet = Image.new('L', (384 * 2, 384 * 6), 40)
for i, r in enumerate(rows):
    im = np.array(Image.open(f"data/orig_jpg/{r['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = r['bbox']
    crop = im[int(y1/1000*H):int(y2/1000*H), int(x1/1000*W):int(x2/1000*W)]
    real = np.array(Image.fromarray(crop).resize((384, 384)))
    sheet.paste(Image.fromarray(real), (0, i * 384))
    seed = 90000 + i
    sheet.paste(Image.open(f'data/synval/{seed}.jpg').convert('L'), (384, i * 384))
    print('real pred:', predict(real), '| want:', r['sys'], r['dia'], r['pulse'])
sheet.save('/tmp/model_input_montage.png')
print('montage saved')
