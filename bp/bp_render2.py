"""UB-402 renderer v2: full device + correct 7-segment geometry + mild aug.

Pipeline: render device at 700x1100 -> crop screen zone (what the OpenCV
detector returns) -> resize 512x256 -> mild augmentations matched to the 10
real photos (they are mostly clean: slight blur, mild glare, exposure spread).
Segment geometry: w=0.62h, t=0.115h, gap=0.035h, slight taper — measured from
real crops 04.12.
"""
import json
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEV_W, DEV_H = 700, 1100
LCD = (215, 265, 490, 870)  # portrait 275x605, aspect ~ real screen
ROWS = [(0.19, 140), (0.49, 140), (0.80, 115)]  # pulse row enlarged (was 90)
DIG_X_RIGHT = 475
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

SEG_ON = {0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd",
          6: "afgedc", 7: "abc", 8: "abcdefg", 9: "abcdfg"}


def seg_polys(x, y, w, h):
    """Clean 7-segment hexagons: a(top) b(top-right) c(bot-right) d(bot)
    e(bot-left) f(top-left) g(middle)."""
    t = 0.115 * h         # it1 geometry — verified to fit (loss→0); 0.09 broke polys
    g = 0.04 * h
    t2 = t / 2
    hw = w - 2 * g
    vh = (h - 2 * g - t) / 2
    def hexh(px, py):
        return [(px + t2, py), (px + hw - t2, py), (px + hw, py + t2),
                (px + hw - t2, py + t), (px + t2, py + t), (px, py + t2)]
    def hexv(px, py):
        return [(px, py + t2), (px + t2, py), (px + t, py + t2),
                (px + t, py + vh - t2), (px + t2, py + vh), (px, py + vh - t2)]
    x0, y0 = x + g, y + g
    return [hexh(x0, y0),                                   # a
            hexv(x0 + hw - t, y0 + t * 0.6),                # b
            hexv(x0 + hw - t, y0 + vh + t * 1.6 + g),       # c
            hexh(x0, y0 + 2 * vh + 2 * g + t * 0.2),        # d
            hexv(x0, y0 + vh + t * 1.6 + g),                # e
            hexv(x0, y0 + t * 0.6),                         # f
            hexh(x0, y0 + vh + g + t * 0.3)]                # g


def draw_number(d, x_right, yc, dh, value, col, ghost=None):
    dw = 0.46 * dh
    gap = 0.09 * dh
    s = str(value)
    x = x_right - len(s) * (dw + gap)
    for ch in s:
        polys = seg_polys(x, yc - dh / 2, dw, dh)
        if ghost:
            for p in polys:
                d.polygon(p, fill=ghost)
        for i, nm in enumerate("abcdefg"):
            if nm in SEG_ON[int(ch)]:
                d.polygon(polys[i], fill=col)
        x += dw + gap


def render_device(sys_v, dia_v, pulse_v, rr):
    img = Image.new("RGB", (DEV_W, DEV_H), (238, 236, 230))
    d = ImageDraw.Draw(img)
    # body
    d.rounded_rectangle([60, 40, 640, 1060], radius=90, fill=(246, 245, 240),
                        outline=(210, 208, 200), width=3)
    d.rounded_rectangle([120, 120, 580, 980], radius=60, fill=(240, 239, 234))
    # brand
    try:
        fb = ImageFont.truetype(FONT, 34)
        fs = ImageFont.truetype(FONT, 22)
    except Exception:
        fb = fs = ImageFont.load_default()
    d.text((250, 150), "A&D Medical", fill=(60, 70, 150), font=fb)
    # LCD window
    x1, y1, x2, y2 = LCD
    # LCD window: luminance from REAL distribution (p10/50/90 = 55/103/144)
    lum = float(np.clip(rr.gauss(103, 30), 40, 180))
    bg = tuple(int(np.clip(lum * f, 0, 255)) for f in (1.0, 1.02, 0.98))
    d.rectangle([x1, y1, x2, y2], fill=bg, outline=(120, 122, 118))
    # digits: SOFT — real digit/bg contrast p50 = 0.63 of bg luminance
    k = rr.gauss(0.63, 0.07)
    seg = tuple(int(np.clip(lum * k * f, 0, 255)) for f in (1.0, 1.02, 0.98))
    # ghost: faint AND blurred (sharp polygons were the giveaway); often absent
    show_ghost = rr.random() < 0.65
    gf = rr.gauss(0.975, 0.012)
    ghost = tuple(int(np.clip(lum * gf * f, 0, 255)) for f in (1.0, 1.02, 0.98)) if show_ghost else None
    # side labels on the BODY right of the LCD (real UB-402: not on glass)
    for txt, yy in (("SYS", 0.10), ("ВЕРХНЕЕ", 0.15), ("мм рт.ст.", 0.20),
                    ("DIA", 0.42), ("НИЖНЕЕ", 0.47), ("мм рт.ст.", 0.52),
                    ("ПУЛЬС", 0.74), ("уд/мин", 0.79)):
        d.text((x2 + 15, y1 + yy * (y2 - y1)), txt, fill=(70, 80, 150), font=fs)
    # left color bar
    bx = x1 + 18
    for i, col in enumerate(((200, 60, 50), (220, 190, 60), (60, 160, 70))):
        d.rectangle([bx, y1 + 120 + i * 130, bx + 14, y1 + 230 + i * 130], fill=col)
    # digits — LAYOUT JITTER: memorizing fixed positions was the sim2real killer
    H = y2 - y1
    jit_rows = [(yc + rr.uniform(-0.05, 0.05),
                 dh * rr.uniform(0.7, 1.3)) for (yc, dh) in ROWS]
    x_right = x2 - rr.uniform(8, 55)
    if show_ghost:
        from PIL import ImageChops, ImageFilter
        lay = Image.new("RGB", (x2 - x1, y2 - y1), bg)
        dl = ImageDraw.Draw(lay)
        for (yc, dh), val in zip(jit_rows, (sys_v, dia_v, pulse_v)):
            draw_number(dl, x_right - x1, yc * H, dh, val, ghost, None)
        lay = lay.filter(ImageFilter.GaussianBlur(2.5))
        mask = ImageChops.difference(lay, Image.new("RGB", lay.size, bg)).convert('L')
        img.paste(lay, (x1, y1), mask)
        d = ImageDraw.Draw(img)
    for (yc, dh), val in zip(jit_rows, (sys_v, dia_v, pulse_v)):
        draw_number(d, x_right, y1 + yc * H, dh, val, seg, None)
    # battery icon
    d.rectangle([x1 + 20, y2 - 40, x1 + 60, y2 - 22], outline=seg)
    d.rectangle([x1 + 24, y2 - 36, x1 + 44, y2 - 26], fill=seg)
    d.text((300, 900), "UB-402", fill=(90, 100, 170), font=fs)
    return img


def screen_crop(img, rr):
    """Simulate detector output: LCD + printed side labels + random margin.
    Aspect jitter matches real VLM bbox spread (0.8-1.5)."""
    x1, y1, x2, y2 = LCD
    ml = rr.uniform(10, 40)
    mr = rr.uniform(60, 150)   # label zone width varies in real bboxes
    mt = rr.uniform(10, 60)
    mb = rr.uniform(10, 60)
    j = lambda: rr.uniform(-10, 10)
    box = (int(x1 - ml + j()), int(y1 - mt + j()), int(x2 + mr + j()), int(y2 + mb + j()))
    return img.crop(box).resize((384, 384), Image.LANCZOS)  # canonical square, L=576


def augment(a, rr):
    h, w = a.shape[:2]
    if rr.random() < 0.7:  # mild perspective
        d = 0.045
        pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jit = np.float32([[rr.uniform(-d, d) * w, rr.uniform(-d, d) * h] for _ in range(4)])
        a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(pts, pts + jit),
                                (w, h), borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(a, cv2.getRotationMatrix2D((w / 2, h / 2), rr.uniform(-5, 5), 1.0),
                       (w, h), borderMode=cv2.BORDER_REPLICATE)
    a = cv2.GaussianBlur(a, (3, 3), rr.uniform(0.8, 2.8))  # real blur p50 Laplacian ~118
    if rr.random() < 0.25:  # motion blur
        k = rr.choice([5, 7])
        M = np.zeros((k, k)); M[k // 2, :] = 1 / k
        a = cv2.filter2D(a, -1, M)
    for _ in range(rr.randrange(0, 3)):  # subtle glare
        ov = np.zeros_like(a)
        cv2.ellipse(ov, (rr.randrange(0, w), rr.randrange(0, h)),
                    (rr.randrange(30, 90), rr.randrange(20, 60)),
                    rr.uniform(0, 180), 0, 360, (255, 255, 255), -1)
        ov = cv2.GaussianBlur(ov, (0, 0), 30)
        a = np.clip(a.astype(np.float32) + ov * rr.uniform(0.08, 0.25), 0, 255)
    a = a.astype(np.float32) * rr.uniform(0.7, 1.2) + rr.uniform(-12, 12)
    a = 255 * (np.clip(a, 0, 255) / 255) ** rr.uniform(0.9, 1.15)
    a = np.clip(a, 0, 255).astype(np.uint8)
    a = a.astype(np.float32) + np.random.default_rng(rr.randrange(1 << 31)).normal(0, rr.uniform(2, 7), a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def sample_value(rr, kind):
    if rr.random() < 0.6:
        lo, hi = {"sys": (100, 168), "dia": (65, 115), "pulse": (61, 109)}[kind]
    else:
        lo, hi = {"sys": (70, 250), "dia": (40, 150), "pulse": (35, 220)}[kind]
    return rr.randint(lo, hi)


def main(n=24, out="data/syn2"):
    os.makedirs(out, exist_ok=True)
    for i in range(n):
        rr = random.Random(5000 + i)
        s, dd, p = (sample_value(rr, k) for k in ("sys", "dia", "pulse"))
        img = render_device(s, dd, p, rr)
        crop = screen_crop(img, rr)
        a = augment(np.array(crop), rr)
        Image.fromarray(a).save(f"{out}/{i:05d}.jpg", quality=rr.randint(70, 88))
        json.dump({"sys": s, "dia": dd, "pulse": p}, open(f"{out}/{i:05d}.json", "w"))
    print(f"rendered {n} -> {out}")


if __name__ == "__main__":
    main()
