"""Video I/O helpers.

Videos are kept as uint8 arrays [T, H, W, 3] and converted to float tensors in
[-1, 1] with layout [1, 3, T, H, W] only when needed.
"""
from __future__ import annotations

import glob
import os
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import torch


def list_videos(video_dir: str) -> list[str]:
    """Sorted ``*.mp4`` files in ``video_dir``."""
    return sorted(glob.glob(os.path.join(video_dir, "*.mp4")))


def read_video(path: str, spatial_factor: int = 1, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Read an mp4 as uint8 RGB [T, H, W, 3].

    H and W are cropped down to a multiple of ``spatial_factor`` by Lanczos resizing
    (a no-op for the 640x480 clips used in the paper).
    """
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"Could not read any frame from {path}")
    h, w = frames[0].shape[:2]
    h2, w2 = h - h % spatial_factor, w - w % spatial_factor
    if (h2, w2) != (h, w):
        frames = [cv2.resize(f, (w2, h2), interpolation=cv2.INTER_LANCZOS4) for f in frames]
    return np.stack(frames, axis=0), fps


def to_tensor(frames: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """uint8 [T, H, W, 3] -> float [1, 3, T, H, W] in [-1, 1]."""
    x = torch.from_numpy(frames).to(device).float().div_(255.0)
    return (2.0 * x - 1.0).permute(3, 0, 1, 2).unsqueeze(0).contiguous()


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """float [1, 3, T, H, W] in [-1, 1] -> uint8 [T, H, W, 3]."""
    x = ((x[0].detach().float().cpu() + 1.0) / 2.0).clamp(0, 1)
    return (x.permute(1, 2, 3, 0).numpy() * 255.0).round().astype(np.uint8)


def clip_to_budget(protected: np.ndarray, clean: np.ndarray, eps: float) -> np.ndarray:
    """Keep uint8 frames within the L_inf budget after rounding.

    ``eps`` is in the [-1, 1] scale, i.e. eps * 127.5 levels on [0, 255]. Rounding
    x + delta to uint8 can exceed that by one level (e.g. 12.75 -> 13), so clip to
    floor(eps * 127.5) around the clean frames.
    """
    budget = int(np.floor(eps * 127.5 + 1e-6))
    lo = np.clip(clean.astype(np.int16) - budget, 0, 255)
    hi = np.clip(clean.astype(np.int16) + budget, 0, 255)
    return np.clip(protected.astype(np.int16), lo, hi).astype(np.uint8)


def save_mp4(frames: np.ndarray, path: str, fps: float = 24.0) -> None:
    """Write uint8 [T, H, W, 3] to a lossless mp4.

    libx264rgb with CRF 0 stores the perturbation pixel-exactly (same setting as the
    LifeGenIP starting kit). Such files play in VLC or ffplay but not in every player.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = frames.shape[1:3]
    enc = ["-c:v", "libx264rgb", "-crf", "0", "-preset", "veryslow",
           "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
           "-colorspace", "rgb", "-color_range", "pc"]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           *enc, path]
    proc = subprocess.run(cmd, input=np.ascontiguousarray(frames, dtype=np.uint8).tobytes(), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while writing {path}")
