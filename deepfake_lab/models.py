"""Small from-scratch CNN and transparent frequency/quality features."""

import numpy as np
import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = (3, 16, 32, 64)
        for a, b in zip(channels, channels[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b),
                       nn.ReLU(), nn.AvgPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3))).squeeze(1)

    def cam(self, x):
        """Signed class activation map for this GAP + linear model, not Grad-CAM."""
        f = self.features(x)
        return (f * self.head.weight.view(1, -1, 1, 1)).sum(dim=1)


def frequency_features(image, bins=16):
    """Radial log power plus RGB moments and gradient magnitudes.

    This intentionally simple baseline may expose acquisition/codec shortcuts.
    It is not a reproduction of a published frequency detector.
    """
    rgb = np.asarray(image, dtype=np.float64) / 255.0
    gray = rgb.mean(axis=2)
    h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * window))) ** 2)
    yy, xx = np.mgrid[:h, :w]
    rr = np.sqrt(((yy - h // 2) / h) ** 2 + ((xx - w // 2) / w) ** 2)
    edges = np.linspace(0, np.sqrt(.5), bins + 1)
    radial = [float(power[(rr >= a) & (rr < b)].mean())
              if ((rr >= a) & (rr < b)).any() else 0. for a, b in zip(edges, edges[1:])]
    moments = [*rgb.mean(axis=(0, 1)), *rgb.std(axis=(0, 1)),
               np.abs(np.diff(gray, axis=0)).mean(), np.abs(np.diff(gray, axis=1)).mean()]
    return np.asarray(radial + moments, dtype=np.float64)
