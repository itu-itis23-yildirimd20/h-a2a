#!/usr/bin/env bash
# Step 5: smoke test on Pick-Place Bowl. For A2A and H-A2A: 100 optimizer steps (fp16, 8 x 4 accumulation), save a
# checkpoint, roll out 2 evaluation episodes. Checks the whole pipeline and measures step time.
# Run from the repo root inside the venv:
#   mkdir -p logs && bash scripts/h_a2a/smoke_test.sh 2>&1 | tee logs/smoke_test.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
export METASIM_FORCE_EXIT_ON_CLOSE=1
export METASIM_CLOSE_TIMEOUT_SEC=8
export HYDRA_FULL_ERROR=1

TASK="libero_90.kitchen_scene1_put_the_black_bowl_on_the_plate"
ZARR="./data_policy/${TASK}FrankaL0_obs:joint_pos_act:joint_pos_34.zarr"
STEPS=${STEPS:-400}          # micro-batches of 8 = 100 optimizer steps of 32
POLICIES=${POLICIES:-"a2a h_a2a"}

nvidia-smi --query-gpu=name,memory.total,temperature.gpu --format=csv,noheader
for POLICY in ${POLICIES}; do
  OUT="./il_outputs/smoke/${POLICY}"
  rm -rf "${OUT}"
  echo "================ ${POLICY}: ${STEPS} micro-batches (8 x 4 accumulation) + 2 eval episodes"
  export policy_name="${POLICY}"
  t0=$(date +%s)
  python ./roboverse_learn/il/train.py --config-name=default_runner.yaml \
    train_config=laptop_6gb \
    task_name="${TASK}" \
    "dataset_config.zarr_path=${ZARR}" \
    train_config.training_params.seed=42 \
    train_config.training_params.num_epochs=1 \
    train_config.training_params.max_train_steps=${STEPS} \
    train_config.training_params.max_val_steps=5 \
    train_config.training_params.device=0 \
    logging.mode=disabled \
    "hydra.run.dir=${OUT}" \
    "checkpoint.save_root_dir=${OUT}" \
    eval_config.policy_runner.obs.obs_type=joint_pos \
    eval_config.policy_runner.action.action_type=joint_pos \
    eval_config.policy_runner.action.delta=0 \
    eval_config.eval_args.task="${TASK}" \
    eval_config.eval_args.max_step=300 \
    eval_config.eval_args.num_envs=1 \
    eval_config.eval_args.sim=mujoco \
    eval_config.eval_args.level=0 \
    +eval_config.eval_args.max_demo=2 \
    train_enable=True \
    eval_enable=True \
    "eval_path=${OUT}/checkpoints/1.ckpt"
  status=$?
  echo "== ${POLICY}: exit ${status}, wall time $(( $(date +%s) - t0 )) s"
  ls -la "${OUT}/checkpoints" 2>/dev/null
  tail -3 "${OUT}/logs.json.txt" 2>/dev/null | cut -c1-400
  find "${OUT}" -name "*.txt" -path "*eval*" -exec sh -c 'echo "-- $1"; grep -E "SuccessOnce|Average Inference" "$1"' _ {} \; 2>/dev/null
done
nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader
echo "== done"
