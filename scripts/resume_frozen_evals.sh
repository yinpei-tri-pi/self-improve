#!/bin/bash
# Resume the paused frozen-pairing held-out evals (paused 2026-12-02 for the S1+S2+Harness work). Each run keeps its
# finished episodes on S3 (eval_s1s2/<run>/<arm>/) and ray_eval skips them, so this only plays the rest.
#   bash scripts/resume_frozen_evals.sh            # all 12
#   bash scripts/resume_frozen_evals.sh s1k_s2base # one lane: s1k_s2base, s1base_s2k or s1k_s2old
set -euo pipefail
cd "$(dirname "$0")/.."
LANE=${1:-all}
B=s3://tri-ml-datasets-uw2/yinpeidai/self_improve/si_dev120
S1BASE=s3://tri-ml-datasets-uw2/yinpeidai/openpi/checkpoints/f0717-270k-bs512-progact/pi05_robocasa_system1/f0717-270k-bs512-progact__progact_granfine_verbsimp_noexec/269999
S2BASE=$B/s2_base/si-base-full0804v4-qwen3vl-4b-gb192-full-vitfull-lr1e5-vitlr2e6-alignerlr1e5-zero2-2n-ep2/checkpoint-5830
OLD=s3://tri-ml-datasets-uw2/yinpeidai/system2_ckpt/qwen_ft_ckpts/system2-full-0804-qwen3vl-4b-gb192-full-vitfull-lr1e5-vitlr2e6-alignerlr1e5-zero2-2n-ep3/checkpoint-17124
declare -A S2=([1]=si-dev120-r01-mix-v4-qwen3vl-4b-sir0-gb192-full-vitfull-lr5e-6-vitlr1e-6-alignerlr5e-6-zero2-2n-new80-ep3/checkpoint-1074
              [2]=si-dev120-r02-mix-v4-qwen3vl-4b-sir1-gb192-full-vitfull-lr5e-6-vitlr1e-6-alignerlr5e-6-zero2-2n-new80-ep3/checkpoint-1094
              [3]=si-dev120-r03-mix-v4-qwen3vl-4b-sir2-gb192-full-vitfull-lr5e-6-vitlr1e-6-alignerlr5e-6-zero2-2n-new80-ep3/checkpoint-1104
              [4]=si-dev120-r04-mix-v4-qwen3vl-4b-sir3-gb192-full-vitfull-lr5e-6-vitlr1e-6-alignerlr5e-6-zero2-2n-new80-ep3/checkpoint-1124)
s1() { echo $B/iter_0$1/s1_ckpts/si-si-dev120-iter0$1/pi05_robocasa_system1/si-si-dev120-iter0${1}__progact_granfine_verbsimp_noexec/24999; }
sub() { AWS_PROFILE=sagemaker .venv/bin/python scripts/s1s2eval_submit.py -- "$@" --nodes 12 --request-gpus 48 | tail -1; }
for k in 1 2 3 4; do
  [[ $LANE == all || $LANE == s1k_s2base ]] && sub --arm new --s1-ckpt $(s1 $k) --s2-ckpt $S2BASE --run target30_1201_s1r0${k}_s2base
  [[ $LANE == all || $LANE == s1base_s2k ]] && sub --arm new --s1-ckpt $S1BASE --s2-ckpt $B/iter_0$k/s2_ckpts/${S2[$k]} --run target30_1201_s1base_s2r0$k
  [[ $LANE == all || $LANE == s1k_s2old ]] && sub --arm old --s1-ckpt $(s1 $k) --s2-ckpt $OLD --run target30_1201_s1r0${k}_s2old
done
