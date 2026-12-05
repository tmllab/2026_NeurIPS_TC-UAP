"""Identity-level multi-frame UAP: parameterization, repetition and I/O.

A UAP is stored as a float tensor ``delta`` of shape [1, 3, N, H, W] in the
[-1, 1] pixel scale used by the VAEs (so ``eps = 0.1`` here equals 12.75/255).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reparameterize(theta: torch.Tensor) -> torch.Tensor:
    """delta = R(theta), paper Eq. 13 (intrinsic temporal modeling).

    delta^1 = theta^1,  delta^n = mean(delta^1..delta^{n-1}) + theta^n  for n >= 2.
    Tensors are [1, C, N, H, W].
    """
    N = theta.shape[2]
    if N <= 1:
        return theta
    out = [theta[:, :, 0]]
    running_sum = theta[:, :, 0]
    for n in range(1, N):
        d_n = running_sum / n + theta[:, :, n]
        out.append(d_n)
        running_sum = running_sum + d_n
    return torch.stack(out, dim=2)


def inverse_reparameterize(delta: torch.Tensor) -> torch.Tensor:
    """theta = R^{-1}(delta)."""
    N = delta.shape[2]
    if N <= 1:
        return delta
    out = [delta[:, :, 0]]
    running_sum = delta[:, :, 0].clone()
    for n in range(1, N):
        out.append(delta[:, :, n] - running_sum / n)
        running_sum = running_sum + delta[:, :, n]
    return torch.stack(out, dim=2)


def repeat_to_length(delta: torch.Tensor, length: int, phase: int = 0) -> torch.Tensor:
    """Repeat_T (paper Eq. 9): tile the N-frame UAP along time and crop ``length`` frames.

    ``phase`` is the UAP frame index aligned with the first returned frame. A window
    starting at frame k of a protected video uses ``phase = k % N``, so it sees exactly
    the perturbation that the full protected video carries at those frames.
    """
    N = delta.shape[2]
    n_tiles = (length + phase + N - 1) // N
    return delta.repeat(1, 1, n_tiles, 1, 1)[:, :, phase:phase + length]


def match_spatial(delta: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Bilinearly resize a UAP to (height, width) if needed, keeping its L_inf budget."""
    if delta.shape[-2:] == (height, width):
        return delta
    eps = float(delta.abs().max())
    B, C, N, h, w = delta.shape
    flat = F.interpolate(delta.reshape(B * C * N, 1, h, w), size=(height, width),
                         mode="bilinear", align_corners=False)
    return flat.reshape(B, C, N, height, width).clamp(-eps, eps)


def protect(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """V' = V + Repeat_T(delta) (paper Sec. 4.3). ``x``: [1, 3, T, H, W] in [-1, 1]."""
    d = match_spatial(delta.to(x.device, x.dtype), x.shape[-2], x.shape[-1])
    return (x + repeat_to_length(d, x.shape[2])).clamp(-1, 1)


def load_uap(path: str) -> torch.Tensor:
    """Load a UAP checkpoint as [1, 3, N, H, W] float32 on CPU."""
    return torch.load(path, map_location="cpu", weights_only=True).float()


def save_uap(delta: torch.Tensor, path: str) -> None:
    torch.save(delta.detach().float().cpu(), path)
