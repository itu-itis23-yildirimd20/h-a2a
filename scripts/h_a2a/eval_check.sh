#!/usr/bin/env bash
# Short checks before the overnight evaluation (about 10-15 min on the RTX 4050 laptop):
#   1. writes the 100 held-out Bowl states (once)
#   2. offline diagnostic of all Tier 1 checkpoints on the held-out training episode (no simulator)
#   3. two closed-loop episodes each for A2A, A2A-Th and H-A2A (seed 0), with videos, to check the pipeline and timing
#   4. the same 2 episodes with 3 evaluations in parallel, to see whether parallel runs are faster overall
#
#   mkdir -p logs && bash scripts/h_a2a/eval_check.sh 2>&1 | tee logs/eval_check.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
mkdir -p logs eval_outputs/check

HELDOUT="roboverse_data/trajs/libero90/libero_90_kitchen_scene1_put_the_black_bowl_on_the_plate_traj_heldout100_v2.pkl"
CK="il_outputs/tier1/bowl"

echo "== 1. held-out states $(date '+%T')"
[ -f "${HELDOUT}" ] && echo "exists: ${HELDOUT}" || python scripts/h_a2a/make_heldout_states.py

echo "== 2. offline diagnostic $(date '+%T')"
python scripts/h_a2a/diagnose_heldout.py --ckpts ${CK}/a2a/seed*/checkpoints/30.ckpt ${CK}/h_a2a/seed*/checkpoints/30.ckpt \
  --split val --out eval_outputs/tier1/bowl/diagnose_val.json 2>&1 | grep -v -i "warn"

echo "== 3. closed loop, 2 episodes each, one at a time $(date '+%T')"
rm -rf eval_outputs/check/*
for spec in "a2a:" "a2a:--gripper_threshold" "h_a2a:"; do
  pol=${spec%%:*}; extra=${spec#*:}
  name=${pol}$([ -n "${extra}" ] && echo "_th")
  start=$(date +%s)
  python scripts/h_a2a/evaluate.py --ckpt ${CK}/${pol}/seed0/checkpoints/30.ckpt --states heldout --episodes 0:2 \
    --video_every 1 --out eval_outputs/check/${name} ${extra} 2>&1 | grep "\[eval\]"
  echo "   ${name}: $(( $(date +%s) - start )) s in total"
done

echo "== 4. same, 3 in parallel $(date '+%T')"
start=$(date +%s)
for spec in "a2a:" "a2a:--gripper_threshold" "h_a2a:"; do
  pol=${spec%%:*}; extra=${spec#*:}
  name=${pol}$([ -n "${extra}" ] && echo "_th")_par
  python scripts/h_a2a/evaluate.py --ckpt ${CK}/${pol}/seed0/checkpoints/30.ckpt --states heldout --episodes 0:2 \
    --out eval_outputs/check/${name} ${extra} > logs/eval_check_${name}.log 2>&1 &
done
wait
echo "   3 parallel evaluations: $(( $(date +%s) - start )) s in total"
grep -h "\[eval\] ep" logs/eval_check_*_par.log
nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu --format=csv,noheader
echo "== done $(date '+%T'). Videos: eval_outputs/check/*/videos/"
