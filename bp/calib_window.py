"""Калибровка v2: окно 0.60-0.98 относительно ПУЛЬСКОЙ строки (без зазоров —
маски строк с полем 10% перекрываются). Ищем, насколько стабильны
верх/низ окна при привязке к pulse-строке."""
import numpy as np

import bp_rowdet_data as D

top, bot = [], []
for f in D.SAMPLES:
    rb = D._row_boxes(f, D.ARCH_IDX[f])
    if rb is None:
        continue
    rows, (_im, H, W) = rb
    bx1, by1, bx2, by2 = D.ARCH_IDX[f]
    px1, py1 = bx1 / 1000 * W, by1 / 1000 * H
    px2, py2 = bx2 / 1000 * W, by2 / 1000 * H
    wy1, wy2 = py1 + 0.60 * (py2 - py1), py1 + 0.98 * (py2 - py1)
    _, pul_t, _, pul_b = rows[2]
    pul_h = max(pul_b - pul_t, 1)
    top.append((wy1 - pul_t) / pul_h)
    bot.append((wy2 - pul_b) / pul_h)

top, bot = np.array(top), np.array(bot)
print(f'n={len(top)}')
print(f'верх окна выше pulse-строки (в высотах pulse): '
      f'p5 {np.percentile(top, 5):.2f} med {np.median(top):.2f} '
      f'p95 {np.percentile(top, 95):.2f}')
print(f'низ окна ниже pulse-строки: '
      f'p5 {np.percentile(bot, 5):.2f} med {np.median(bot):.2f} '
      f'p95 {np.percentile(bot, 95):.2f}')
