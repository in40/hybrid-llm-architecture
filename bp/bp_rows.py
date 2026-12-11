"""Frozen row locator (valley method, §13 revision 10.12).

locate(gray) -> (k, [(a,b)x3]) | None: rotation k (np.rot90 counterclockwise)
whose row profile has a digit zone (>=25% of max, spanning >=35% of height)
splittable into 3 humps by the two deepest valleys (separation >=15% of zone,
hump >=8% of crop). 0/180 ambiguity is NOT resolved here (profile symmetric) —
callers resolve it with band-model likelihood (read band at k and k+2, take
higher log-prob).
"""
import cv2
import numpy as np


def profile(gray):
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    return (th > 0).mean(axis=1)


def humps_in(prof):
    mx = prof.max()
    if mx <= 0:
        return None
    on = prof >= 0.25 * mx
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return None
    a, b = idx[0], idx[-1]
    zone = b - a
    if zone < 0.35 * len(prof):
        return None
    p = np.convolve(prof[a:b + 1], np.ones(5) / 5, mode='same')
    sep = int(0.15 * zone)
    cuts = []
    for i in np.argsort(p):
        if i < sep or i > zone - sep:
            continue
        if all(abs(i - c) >= sep for c in cuts):
            cuts.append(i)
        if len(cuts) == 2:
            break
    if len(cuts) < 2:
        return None
    cuts.sort()
    bounds = [0] + cuts + [zone]
    hm = [(a + bounds[j], a + bounds[j + 1]) for j in range(3)]
    if any((y - x) < 0.08 * len(prof) for x, y in hm):
        return None
    return hm


def locate(gray, rots=(0, 1, 2, 3)):
    # rots: на bbox-кропах (квадрат 384) max-mass выбирает 90/270 в 67%
    # кадров — на валидированном полном кадре ambiguity только 0/180
    best = None
    for k in rots:
        g = np.rot90(gray, k) if k else gray
        hm = humps_in(profile(g))
        if hm:
            mass = sum(profile(g)[x:y + 1].sum() for x, y in hm)
            if best is None or mass > best[2]:
                best = (k, hm, mass)
    return (best[0], best[1]) if best else (None, None)
