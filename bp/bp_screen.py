"""Self-contained screen detector (no VLM): фото тонометра -> bbox экрана.

Экран тонометра — светящийся прямоугольник: Otsu по яркости, крупнейший
контур с проверками площади/aspect, minAreaRect -> axis-aligned bbox.
Формат выхода — тот же 0..1000 что в labels_archive (drop-in замена VLM-bbox).
"""
import cv2
import numpy as np


def detect_screen(gray):
    H, W = gray.shape
    s = 640 / max(H, W)
    small = cv2.resize(gray, (int(W * s), int(H * s)))
    blur = cv2.bilateralFilter(small, 9, 75, 75)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best, best_fill = None, 0
    for cand in (th, 255 - th):  # светлый и тёмный экран
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE,
                                np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            a = cv2.contourArea(c)
            if a < 0.04 * small.size or a > 0.85 * small.size:
                continue
            rect = cv2.minAreaRect(c)
            (w, h) = rect[1]
            if min(w, h) < 20 or max(w, h) / max(min(w, h), 1) > 5:
                continue
            fill = a / max(w * h, 1)  # прямоугольность
            if fill < 0.75 or fill <= best_fill:
                continue
            box = cv2.boxPoints(rect) / s  # в исходные пиксели
            x1, y1 = box.min(0)
            x2, y2 = box.max(0)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if (x2 - x1) < 40 or (y2 - y1) < 25:
                continue
            best, best_fill = (x1, y1, x2, y2), fill
    if best is None:
        return None
    return [int(1000 * best[0] / W), int(1000 * best[1] / H),
            int(1000 * best[2] / W), int(1000 * best[3] / H)]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1)
