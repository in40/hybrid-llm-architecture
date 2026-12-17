"""Компактная U-Net для детекции строк/экрана (общая для train/bench/eval)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(co, co, 3, padding=1), nn.ReLU())


class UNet3(nn.Module):
    """вход 1×H×W (серое), выход n_out каналов-масок
    (3 строки sys/dia/pulse; 4-й канал = pulse-окно 0.60-0.98 от bbox)."""

    def __init__(self, c=16, n_out=3):
        super().__init__()
        self.d1 = block(1, c)
        self.d2 = block(c, c * 2)
        self.d3 = block(c * 2, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.u2 = block(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.u1 = block(c * 2, c)
        self.head = nn.Conv2d(c, n_out, 1)

    def forward(self, x):
        e1 = self.d1(x)
        e2 = self.d2(F.max_pool2d(e1, 2))
        e3 = self.d3(F.max_pool2d(e2, 2))
        u2 = self.u2(torch.cat([self.up2(e3), e2], 1))
        u1 = self.u1(torch.cat([self.up1(u2), e1], 1))
        return self.head(u1)
