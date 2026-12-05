"""Protect videos with a trained TC-UAP (paper Sec. 4.3): V' = V + Repeat_T(delta).

The UAP is tiled along time from its first frame, so videos of any length are
supported without further optimization.

Example:
    python -m tc_uap.apply --uap outputs/id01/tc_uap.pt \
        --video_dir data/id01/test

Protected videos are written to ``protected/`` next to the UAP file unless
``--output_dir`` is given.
"""
from __future__ import annotations

import argparse
import os

from tqdm import tqdm

from .data import clip_to_budget, list_videos, read_video, save_mp4, to_tensor, to_uint8
from .uap import load_uap, protect


def main() -> None:
    p = argparse.ArgumentParser(description="Apply a TC-UAP to videos")
    p.add_argument("--uap", required=True, help="Path to tc_uap.pt")
    p.add_argument("--video_dir", required=True, help="Folder with the clips to protect")
    p.add_argument("--output_dir", default=None,
                   help="Output folder (default: protected/ next to the UAP file)")
    args = p.parse_args()
    args.output_dir = args.output_dir or os.path.join(os.path.dirname(args.uap), "protected")

    delta = load_uap(args.uap)
    eps = float(delta.abs().max())
    paths = list_videos(args.video_dir)
    print(f"[apply] UAP {tuple(delta.shape)} (max|delta|={eps:.4f}) -> {len(paths)} videos")

    for path in tqdm(paths):
        frames, fps = read_video(path)
        x_adv = protect(to_tensor(frames), delta)
        out = clip_to_budget(to_uint8(x_adv), frames, eps)
        save_mp4(out, os.path.join(args.output_dir, os.path.basename(path)), fps=fps)
    print(f"[apply] wrote lossless mp4 files to {args.output_dir}")


if __name__ == "__main__":
    main()
