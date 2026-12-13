#!/usr/bin/env bash
# Step 1a: replay the 50 Pick-Place Bowl demonstrations in MuJoCo and save them.
# tot_steps_after_success = 60 (released default 20) so the recordings keep the release.
# Run from the repo root inside the venv:
#   bash scripts/h_a2a/collect_bowl.sh 2>&1 | tee logs/collect_bowl.log
set -euo pipefail

cd "$(dirname "$0")/../.."
unset PYTHONPATH                 # keep ROS (python 3.12) packages out
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
export METASIM_FORCE_EXIT_ON_CLOSE=1
mkdir -p logs

TASK="libero_90.kitchen_scene1_put_the_black_bowl_on_the_plate"

echo "== env"
python -V
python -c "import mujoco, torch; print('mujoco', mujoco.__version__, '| cuda', torch.cuda.is_available())"
git log --oneline -1

echo "== collect ${TASK} (mujoco, tot_steps_after_success=60)"
start=$(date +%s)
python ./scripts/advanced/collect_demo.py \
  --sim=mujoco \
  --renderer=mujoco \
  --task="${TASK}" \
  --num_envs=1 \
  --headless \
  --run_all \
  --tot_steps_after_success=60 \
  --cust_name=h_a2a \
  --level=0
echo "== collection took $(( $(date +%s) - start )) s"

echo "== saved demos"
find roboverse_demo -maxdepth 4 -type d -path "*h_a2a*" | sort
for status in success failed; do
  n=$(find roboverse_demo -type d -path "*h_a2a*/${status}/demo_*" 2>/dev/null | wc -l)
  echo "${status}: ${n}"
done
echo "== first success demo files"
first=$(find roboverse_demo -type d -path "*h_a2a*/success/demo_*" 2>/dev/null | sort | head -1)
[ -n "${first}" ] && ls -la "${first}" | head -20
echo "== done"
