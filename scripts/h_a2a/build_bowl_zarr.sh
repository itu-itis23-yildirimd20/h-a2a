#!/usr/bin/env bash
# Step 1b: keep the Pick-Place Bowl replays that release, write the training zarr, print its event statistics.
# Run from the repo root inside the venv:
#   mkdir -p logs && bash scripts/h_a2a/build_bowl_zarr.sh 2>&1 | tee logs/build_bowl_zarr.log
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
mkdir -p logs data_policy

TASK="libero_90.kitchen_scene1_put_the_black_bowl_on_the_plate"
DEMO_DIR="roboverse_demo/demo_mujoco/${TASK}-h_a2a/robot-franka/success"
NAME="${TASK}FrankaL0_obs:joint_pos_act:joint_pos"   # il_run.sh: ${task}FrankaL${level}_${extra}_${demo_num}.zarr

echo "== select demos that release"
python scripts/h_a2a/select_demos.py --demo_dir "${DEMO_DIR}" --require release --out logs/bowl_release_demos.txt
N=$(wc -w < logs/bowl_release_demos.txt)

echo "== write zarr (${N} demos)"
python roboverse_learn/il/data2zarr_dp.py \
  --task_name "${NAME}" \
  --expert_data_num 1000 \
  --metadata_dir "${DEMO_DIR}" \
  --include_demos logs/bowl_release_demos.txt \
  --action_space joint_pos \
  --observation_space joint_pos

ZARR="data_policy/${NAME}_${N}.zarr"
echo "== event statistics of ${ZARR}"
python scripts/h_a2a/zarr_stats.py "${ZARR}"
echo "== train with: --task_name_set ${TASK} --sim_set mujoco --demo_num ${N}"
