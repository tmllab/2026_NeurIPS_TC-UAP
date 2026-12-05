#!/bin/bash
set -e

DATA=data/id01
VAE=ltx
OUT=outputs/id01

#   --uap_frames       N, number of UAP frames
#   --window           L, sliding-window length
#   --eps              L_inf budget in the [-1, 1] scale (2 * budget / 255, e.g. 16/255 -> 0.125)
#   --lr, --epochs     Adam learning rate and number of epochs over all sliding windows
#   --lambda_temporal  weight of the surrogate temporal-attack loss
python -m tc_uap.train \
    --video_dir $DATA/train \
    --vae $VAE \
    --uap_frames 9 \
    --window 25 \
    --eps 0.1 \
    --lr 4e-3 \
    --epochs 1 \
    --lambda_temporal 1.0

python -m tc_uap.apply \
    --uap $OUT/tc_uap.pt \
    --video_dir $DATA/test

python -m tc_uap.eval_vae \
    --uap $OUT/tc_uap.pt \
    --video_dir $DATA/test \
    --vae $VAE
