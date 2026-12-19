#!/usr/bin/env bash
# Short checks after the Tier 1 Bowl evaluation (~10 min, GPU must be free):
#   1. why H-A2A's event head rarely switches (label check, how sure the head is, threshold sweep)   ~3-5 min
#   2. latency per policy call, A2A vs H-A2A, alone on the GPU (criterion c)                         ~2-3 min
#
#   mkdir -p logs && bash scripts/h_a2a/diagnose_bowl_today.sh 2>&1 | tee logs/diagnose_bowl_today.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
CK="il_outputs/tier1/bowl"

echo "== 1. event head $(date '+%T')"
python scripts/h_a2a/diagnose_event_head.py --ckpts ${CK}/h_a2a/seed*/checkpoints/30.ckpt 2>&1 | grep -v -i "warn"

echo "== 2. latency $(date '+%T')"
python scripts/h_a2a/bench_latency.py \
  --ckpts ${CK}/a2a/seed0/checkpoints/30.ckpt ${CK}/h_a2a/seed0/checkpoints/30.ckpt \
          ${CK}/a2a/seed1/checkpoints/30.ckpt ${CK}/h_a2a/seed1/checkpoints/30.ckpt 2>&1 | grep -v -i "warn"
nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm --format=csv,noheader
echo "== done $(date '+%T')"
