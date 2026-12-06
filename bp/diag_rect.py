"""Diagnostic: does perspective rectification of real crops help?

For the 60 sharpest real photos: crop A = current path (axis-aligned VLM bbox
-> 384x384 squash); crop B = rectified (LCD quad found inside bbox via
threshold+contour -> warpPerspective -> 384x384). Same model, same decode.
Reports per-value acc A vs B on the SAME subset + quad-detection rate.
Saves side-by-side sheets for visual check.
"""
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image

from bp_model import BPNet, decode

dev = 'cuda'
m = BPNet('A1', d=384, nl=12, i=472).to(dev)
m.load_state_dict(torch.load('bp_MAIN_A1.pt', map_location=dev))
m.eval()

LAB = json.load(open('data/labels_archive.json'))


def bbox_px(r, W, H):
    x1, y1, x2, y2 = r['bbox']
    return int(x1 / 1000 * W), int(y1 / 1000 * H), int(x2 / 1000 * W), int(y2 / 1000 * H)


def find_quad(im, x1, y1, x2, y2):
    """Rotated-rect of the LCD inside expanded bbox; None if implausible.
    Returns (quad, angle_deg)."""
    m = max(8, int(0.15 * max(x2 - x1, y2 - y1)))
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(im.shape[1], x2 + m), min(im.shape[0], y2 + m)
    roi = im[Y1:Y2, X1:X2]
    roi = cv2.GaussianBlur(roi, (5, 5), 0)
    _, th = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() > 128:  # LCD dark-on-bright photo: invert
        th = 255 - th
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    (cx, cy), (w, h), ang = rect
    if w * h < 0.4 * (x2 - x1) * (y2 - y1) or w * h > 2.2 * (x2 - x1) * (y2 - y1):
        return None
    if min(w, h) < 24:
        return None
    box = cv2.boxPoints(rect)
    # order tl,tr,br,bl relative to ROI
    s = box.sum(1)
    d = np.diff(box, axis=1).ravel()
    os_, od = np.argsort(s), np.argsort(d)
    quad = np.array([box[os_[0]], box[od[0]], box[os_[3]], box[od[3]]], np.float32)
    return quad, ang, (X1, Y1, X2, Y2)


def warp(im, quad):
    dst = np.array([[0, 0], [383, 0], [383, 383], [0, 383]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(im, M, (384, 384))


def squash(crop):
    t = torch.tensor(crop.astype(np.float32)[None, None] / 255.0)
    t = torch.nn.functional.interpolate(t, size=(384, 384), mode='bilinear',
                                        align_corners=False)
    return (t[0, 0].numpy() * 255).clip(0, 255).astype(np.uint8)


@torch.no_grad()
def read(x_np):
    x = torch.tensor(x_np.astype(np.float32)[None, None] / 255.0, device=dev)
    inp = torch.tensor([[12]], device=dev)
    for _ in range(14):
        lg = m(x, inp)[:, -1].argmax(-1, keepdim=True)
        inp = torch.cat([inp, lg], 1)
        if int(lg) == 11:
            break
    parts = decode(inp[0, 1:].tolist()).split()
    got = [int(p) if p.isdigit() else -1 for p in (parts + ['', '', ''])[:3]]
    return got


# rank by sharpness of bbox crop, take top 60
cands = []
for r in LAB:
    if r['sys'] is None or not r.get('bbox'):
        continue
    im = np.array(Image.open(f"data/orig_jpg/{r['file']}").convert('L'))
    H, W = im.shape
    x1, y1, x2, y2 = bbox_px(r, W, H)
    crop = im[y1:y2, x1:x2]
    if min(crop.shape) < 32:
        continue
    cands.append((cv2.Laplacian(crop, cv2.CV_32F).var(), r, im, (x1, y1, x2, y2)))
cands.sort(key=lambda t: -t[0])
cands = cands[:60]

okA = [0, 0, 0]
okB = [0, 0, 0]
triA = triB = n = quad_ok = 0
angles = []
os.makedirs('rect_sheet', exist_ok=True)
for k, (sh, r, im, (x1, y1, x2, y2)) in enumerate(cands):
    cropA = squash(im[y1:y2, x1:x2])
    fq = find_quad(im, x1, y1, x2, y2)
    if fq is None:
        cropB = cropA
    else:
        quad, ang, (X1, Y1, X2, Y2) = fq
        quad_ok += 1
        angles.append(ang)
        cropB = warp(im[Y1:Y2, X1:X2], quad)  # quad is expanded-ROI-relative
    want = [r['sys'], r['dia'], r['pulse']]
    gA, gB = read(cropA), read(cropB)
    n += 1
    for j in range(3):
        okA[j] += gA[j] == want[j]
        okB[j] += gB[j] == want[j]
    triA += gA == want
    triB += gB == want
    if k < 12:  # visual sheet
        sheet = np.concatenate([cropA, np.full((384, 4), 128, np.uint8), cropB], 1)
        Image.fromarray(sheet).save(f'rect_sheet/{k:02d}_{r["file"][:12]}.jpg',
                                    quality=80)
print(f"n={n} quad_detected={quad_ok}")
if angles:
    a = np.abs(np.array(angles))
    print(f"|angle| deg: p50 {np.percentile(a, 50):.1f} p90 {np.percentile(a, 90):.1f} max {a.max():.1f}")
print(f"A (bbox squash):  per-value {okA}  triple {triA}/{n}")
print(f"B (rectified):    per-value {okB}  triple {triB}/{n}")
print("DONE")
