"""Row-det предсказания на полном фото: 3 бокса строк (px) или None."""
import cv2
import numpy as np
import torch

SIZE = 128


def make_rowdet(ckpt, dev, n_out=4):
    from bp_unet import UNet3
    rd = UNet3(n_out=n_out).to(dev)
    rd.load_state_dict(torch.load(ckpt, map_location=dev))
    rd.eval()
    return rd


def predict_rows(rd, im, dev):
    H, W = im.shape
    small = cv2.resize(im, (SIZE, SIZE))
    with torch.no_grad():
        m = torch.sigmoid(rd(torch.tensor(
            small.astype(np.float32)[None, None] / 255,
            device=dev))).cpu().numpy()[0]
    boxes = []
    for ch in range(3):
        mm = (m[ch] > 0.5).astype(np.uint8)
        if mm.sum() < 15:
            return None
        ys, xs = np.where(mm > 0)
        boxes.append((xs.min() / SIZE * W, ys.min() / SIZE * H,
                      xs.max() / SIZE * W, ys.max() / SIZE * H))
    return boxes
