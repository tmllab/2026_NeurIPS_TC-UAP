"""Train an identity-level TC-UAP (paper Algorithm 1, Appendix B.3).

Example (paper setting):
    python -m tc_uap.train --video_dir data/id01/train --vae ltx

The UAP is saved to ``outputs/<identity>/tc_uap.pt`` (``outputs/id01`` here) unless
``--output_dir`` is given.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from .data import list_videos, read_video, to_tensor
from .temporal_attacks import avg2
from .uap import inverse_reparameterize, repeat_to_length, reparameterize, save_uap
from .vae import BACKENDS, load_vae


def train_tc_uap(
    vae,
    videos: list[np.ndarray],
    uap_frames: int = 9,
    window: int = 25,
    eps: float = 0.1,
    lr: float = 4e-3,
    epochs: int = 1,
    lambda_temporal: float = 1.0,
    use_itm: bool = True,
    device: str = "cuda",
) -> tuple[torch.Tensor, dict]:
    """Optimize delta_y over sliding windows of the training videos.

    Args:
        videos: uint8 arrays [T_i, H, W, 3] of one identity (all with the same H, W).
        uap_frames: N, number of UAP frames (Sec. 4.1).
        window: L, sliding-window length (Sec. 4.1). Must be a valid VAE length (1 + r_t * k).
        lambda_temporal: lambda in Eq. 14; 0 disables the surrogate temporal-attack loss (avg2).
        use_itm: use the intrinsic temporal modeling reparameterization R (Eq. 13).

    Returns:
        (delta, info) with delta of shape [1, 3, N, H, W].
    """
    if not vae.is_valid_len(window):
        raise ValueError(f"window={window} is not a valid temporal length for {vae.name} "
                         f"(needs 1 + {vae.temporal_factor}k)")
    H, W = videos[0].shape[1:3]
    if any(v.shape[1:3] != (H, W) for v in videos):
        raise ValueError("All training videos must share the same resolution")

    # Every window start k of every video that fits a full window.
    windows = [(i, k) for i, v in enumerate(videos) for k in range(v.shape[0] - window + 1)]
    if not windows:
        raise ValueError(f"No training video has at least {window} frames")

    # theta ~ U(-0.01, 0.01) (Algorithm 1, line 1). Without ITM, theta is delta itself.
    theta = torch.empty(1, 3, uap_frames, H, W, device=device).uniform_(-0.01, 0.01)
    theta = torch.nn.Parameter(theta)
    optimizer = torch.optim.Adam([theta], lr=lr)
    R = reparameterize if use_itm else (lambda t: t)
    R_inv = inverse_reparameterize if use_itm else (lambda d: d)
    use_temporal = lambda_temporal > 0 and window > 1

    print(f"[train] {len(videos)} videos, {len(windows)} windows of {window} frames, "
          f"N={uap_frames}, eps={eps}, lr={lr}, epochs={epochs}, "
          f"ITM={use_itm}, lambda={lambda_temporal}")

    step = 0
    for epoch in range(epochs):
        order = list(windows)
        random.shuffle(order)
        pbar = tqdm(order, desc=f"epoch {epoch + 1}/{epochs}")
        for vid, k in pbar:
            optimizer.zero_grad()
            x = to_tensor(videos[vid][k:k + window], device)            # clean window X
            phase = k % uap_frames                                      # align with Repeat_T(delta) on V_i

            def protected_window() -> torch.Tensor:                     # X' = window of V_i + Repeat(delta)
                d = repeat_to_length(R(theta), window, phase)
                return (x + d).clamp(-1, 1)

            # L_lat (Eq. 11)
            with torch.no_grad():
                z = vae.encode(x)
            loss_lat = -(vae.encode(protected_window()) - z).pow(2).mean()
            loss_lat.backward()

            # L_temporal (Eq. 12); backpropagated separately to keep peak memory low.
            loss_tmp_val = 0.0
            if use_temporal:
                with torch.no_grad():
                    z_t = vae.encode(avg2(x))
                loss_tmp = -(vae.encode(avg2(protected_window())) - z_t).pow(2).mean()
                (lambda_temporal * loss_tmp).backward()
                loss_tmp_val = loss_tmp.item()

            optimizer.step()

            # L_inf projection in delta-space (Eq. 15)
            with torch.no_grad():
                theta.data.copy_(R_inv(R(theta).clamp(-eps, eps)))

            step += 1
            pbar.set_postfix(lat=f"{loss_lat.item():.4f}", tmp=f"{loss_tmp_val:.4f}")

    with torch.no_grad():
        delta = R(theta).detach()
    return delta, {"steps": step, "windows": len(windows), "epochs": epochs}


def main() -> None:
    p = argparse.ArgumentParser(description="Train an identity-level TC-UAP")
    p.add_argument("--video_dir", required=True, help="Folder with the training clips of one identity")
    p.add_argument("--output_dir", default=None,
                   help="Output folder (default: outputs/<identity>, e.g. outputs/id01 for data/id01/train)")
    p.add_argument("--vae", default="ltx", choices=BACKENDS)
    p.add_argument("--model_path", default=None,
                   help="VAE checkpoint (default: the README download location for --vae)")
    p.add_argument("--uap_frames", type=int, default=9, help="N, number of UAP frames")
    p.add_argument("--window", type=int, default=25, help="L, sliding-window length")
    p.add_argument("--eps", type=float, default=0.1, help="L_inf budget in the [-1, 1] scale (2 * budget / 255, e.g. 16/255 -> 0.125)")
    p.add_argument("--lr", type=float, default=4e-3, help="Adam learning rate")
    p.add_argument("--epochs", type=int, default=1, help="Number of epochs over all sliding windows")
    p.add_argument("--lambda_temporal", type=float, default=1.0,
                   help="Weight of the surrogate temporal-attack loss; 0 disables it")
    p.add_argument("--no_itm", action="store_true",
                   help="Disable the intrinsic temporal modeling reparameterization")
    args = p.parse_args()
    if args.output_dir is None:
        d = os.path.normpath(args.video_dir)
        name = os.path.basename(d)
        if name in ("train", "test"):
            name = os.path.basename(os.path.dirname(d))
        args.output_dir = os.path.join("outputs", name)

    random.seed(0)
    torch.manual_seed(0)
    os.makedirs(args.output_dir, exist_ok=True)

    vae = load_vae(args.vae, args.model_path)
    paths = list_videos(args.video_dir)
    if not paths:
        raise SystemExit(f"No .mp4 files found in {args.video_dir}")
    videos = []
    for path in paths:
        frames, _ = read_video(path, vae.spatial_factor)
        videos.append(frames)
        print(f"  {os.path.basename(path)}: {frames.shape[0]} frames, {frames.shape[2]}x{frames.shape[1]}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    delta, info = train_tc_uap(
        vae, videos,
        uap_frames=args.uap_frames, window=args.window, eps=args.eps, lr=args.lr,
        epochs=args.epochs, lambda_temporal=args.lambda_temporal,
        use_itm=not args.no_itm,
    )
    info["seconds"] = time.time() - t0
    if torch.cuda.is_available():
        info["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 1024 ** 3

    out_path = os.path.join(args.output_dir, "tc_uap.pt")
    save_uap(delta, out_path)
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump({**vars(args), "vae_name": vae.name,
                   "train_videos": [os.path.basename(x) for x in paths], **info}, f, indent=2)
    print(f"[train] saved {out_path}  shape={tuple(delta.shape)}  max|delta|={delta.abs().max():.4f}")


if __name__ == "__main__":
    main()
