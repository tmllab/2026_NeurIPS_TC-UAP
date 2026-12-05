"""Temporal attacks (paper Table 4).

Each attack maps a video tensor [B, C, T, H, W] to a tensor of the same shape and
acts independently on every (c, h, w) location along the time axis.

    avg2    T(V)_t = 0.5 V_t + 0.5 V_{t+1}           surrogate attack used in training (Eq. 12)
    avg5    box filter, window 5                     unseen attack, Table 3 "Box Filter"
    gauss   Gaussian filter, sigma = 2               unseen attack, Table 3 "Gaussian Filter"
    lpf     temporal FFT low-pass, keep k = 8 bins   unseen attack, Table 3 "Low-pass Filter"
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def avg2(x: torch.Tensor) -> torch.Tensor:
    """Average each pair of adjacent frames (0.5 / 0.5). The last frame repeats the last pair."""
    if x.shape[2] <= 1:
        return x.clone()
    mids = 0.5 * x[:, :, :-1] + 0.5 * x[:, :, 1:]
    return torch.cat([mids, mids[:, :, -1:]], dim=2)


def box_filter(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Centered moving average with window k (truncated at the borders)."""
    T = x.shape[2]
    if T <= 1:
        return x.clone()
    half = k // 2
    parts = [x[:, :, max(0, t - half):min(T, t + half + 1)].mean(dim=2, keepdim=True) for t in range(T)]
    return torch.cat(parts, dim=2)


def gaussian_filter(x: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """1D Gaussian low-pass along T with radius round(3 sigma), replicate padding."""
    if x.shape[2] <= 1:
        return x.clone()
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(2 * radius + 1, device=x.device, dtype=x.dtype) - radius
    kernel = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    C = x.shape[1]
    kernel = (kernel / kernel.sum()).view(1, 1, -1, 1, 1).expand(C, 1, -1, 1, 1).contiguous()
    xp = F.pad(x, (0, 0, 0, 0, radius, radius), mode="replicate")
    return F.conv3d(xp, kernel, groups=C)


def low_pass_filter(x: torch.Tensor, k: int = 8) -> torch.Tensor:
    """Temporal FFT low-pass: keep the DC term and the first k frequency bins."""
    T = x.shape[2]
    if T <= 1:
        return x.clone()
    X = torch.fft.rfft(x.float(), dim=2)
    X[:, :, k + 1:] = 0
    return torch.fft.irfft(X, n=T, dim=2).to(x.dtype)


# Attacks never seen during optimization, used for the robustness evaluation (Table 3).
UNSEEN_ATTACKS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "avg5": lambda x: box_filter(x, 5),
    "gauss": lambda x: gaussian_filter(x, 2.0),
    "lpf": lambda x: low_pass_filter(x, 8),
}
