"""Rectification prototype: raw photo -> выпрямленный прямоугольник экрана.

Контур экрана (Canny + largest quad) с bbox-VLM как ROI-подсказкой;
фолбэк — axis-aligned bbox crop (флаг ok=False). Канонический размер 384x384.
"""
import cv2
import numpy as np


def order_corners(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def find_screen_quad(gray, hint=None):
    """hint: (x1,y1,x2,y2) в долях 0..1000 (VLM bbox). Возвращает 4x2 px или None."""
    H, W = gray.shape
    if hint:
        x1, y1, x2, y2 = (int(v / 1000 * s) for v, s in
                          zip(hint, (W, H, W, H)))
        mx, my = int(.35 * (x2 - x1)), int(.35 * (y2 - y1))
        roi = gray[max(0, y1 - my):min(H, y2 + my),
                   max(0, x1 - mx):min(W, x2 + mx)]
        off = (max(0, x1 - mx), max(0, y1 - my))
    else:
        roi, off = gray, (0, 0)
    if roi.size == 0 or min(roi.shape) < 40:
        return None
    big = cv2.resize(roi, None, fx=2, fy=2)
    blur = cv2.GaussianBlur(big, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    best, area0 = None, 0
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.05):
            ap = cv2.approxPolyDP(c, eps * peri, True)
            if len(ap) == 4 and cv2.contourArea(ap) > 0.15 * big.size:
                a = cv2.contourArea(ap)
                if a > area0:
                    quad = order_corners(
                        ap.reshape(4, 2).astype(np.float32) / 2 + off)
                    # отбраковка вырожденных
                    if min(np.linalg.norm(quad[i] - quad[(i + 1) % 4])
                           for i in range(4)) > 30:
                        best, area0 = quad, a
                break
    return best


def rectify(gray, hint=None, out=384):
    quad = find_screen_quad(gray, hint)
    if quad is None:
        return None, False
    # order_corners возвращает [tl, tr, br, bl]
    dst = np.array([[0, 0], [out - 1, 0], [out - 1, out - 1],
                    [0, out - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(gray, M, (out, out)), True
