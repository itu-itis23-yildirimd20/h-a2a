#!/usr/bin/env bash
# Tier 2 training on Pick-Place Bowl (proposal: variants and RQ3 ablations, two seeds each), 30 epochs, same protocol.
# Default queue = the runs that explain H-A2A's Tier 1 failure first: no oversampling (h_a2a_rho1), gripper in the
# history (h_a2a_fullhist), per-step head (a2a_bce), A2A + oversampling (a2a_os); seeds 0 and 1 (same GPU as Tier 1).
# training only. Evaluation runs later on the saved checkpoints, with the release-aware protocol.
#
# Order: every policy for seed 0, then every policy for seed 1.
# Finished runs (checkpoints/30.ckpt present) are skipped: re-running the script resumes the queue.
# An interrupted run restarts from scratch. Stop any time with Ctrl+C.
#
#   mkdir -p logs && bash scripts/h_a2a/train_tier2_bowl.sh 2>&1 | tee -a logs/tier2_bowl_queue.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export HYDRA_FULL_ERROR=1
mkdir -p logs

TASK="libero_90.kitchen_scene1_put_the_black_bowl_on_the_plate"
ZARR="./data_policy/${TASK}FrankaL0_obs:joint_pos_act:joint_pos_34.zarr"
SEEDS=${SEEDS:-"0 1"}
POLICIES=${POLICIES:-"h_a2a_rho1 h_a2a_fullhist a2a_bce a2a_os"}
EPOCHS=30
SUMMARY="logs/tier2_bowl_summary.txt"

train() {  # policy seed out epochs max_micro_batches
  local policy=$1 seed=$2 out=$3 epochs=$4 max_steps=$5
  policy_name="${policy}" python ./roboverse_learn/il/train.py --config-name=default_runner.yaml \
    train_config=laptop_6gb \
    task_name="${TASK}" \
    "dataset_config.zarr_path=${ZARR}" \
    train_config.training_params.seed="${seed}" \
    train_config.training_params.num_epochs="${epochs}" \
    train_config.training_params.max_train_steps="${max_steps}" \
    train_config.training_params.device=0 \
    logging.mode=disabled \
    "hydra.run.dir=${out}" \
    "checkpoint.save_root_dir=${out}" \
    train_enable=True \
    eval_enable=False
}

[ -d "${ZARR}" ] || { echo "missing ${ZARR}: run scripts/h_a2a/build_bowl_zarr.sh first"; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu --format=csv,noheader

# ---- preflight: 40 micro-batches of EVERY queued policy with this exact command (~1 min each). Abort on any error,
# so a broken variant config cannot waste the night.
for POLICY in ${POLICIES}; do
  echo "== preflight ${POLICY} $(date '+%F %T')"
  PRE="./il_outputs/tier2_preflight/${POLICY}"
  rm -rf "${PRE}"
  if train "${POLICY}" 0 "${PRE}" 1 40 > "logs/tier2_preflight_${POLICY}.log" 2>&1 && [ -f "${PRE}/checkpoints/1.ckpt" ]; then
    echo "== preflight ${POLICY} OK"
    rm -rf "${PRE}"
  else
    echo "== preflight ${POLICY} FAILED, nothing queued. Last lines of logs/tier2_preflight_${POLICY}.log:"
    tail -25 "logs/tier2_preflight_${POLICY}.log"
    exit 1
  fi
done
echo "== preflight OK: queue: seeds [${SEEDS}] x [${POLICIES}], ${EPOCHS} epochs"

# ---- queue
for SEED in ${SEEDS}; do
  for POLICY in ${POLICIES}; do
    OUT="./il_outputs/tier2/bowl/${POLICY}/seed${SEED}"
    CKPT="${OUT}/checkpoints/${EPOCHS}.ckpt"
    if [ -f "${CKPT}" ]; then
      echo "== skip ${POLICY} seed ${SEED}: ${CKPT} exists"
      continue
    fi
    rm -rf "${OUT}"
    LOG="logs/tier2_bowl_${POLICY}_seed${SEED}.log"
    start=$(date +%s)
    echo "== start ${POLICY} seed ${SEED} at $(date '+%F %T') -> ${LOG}"
    train "${POLICY}" "${SEED}" "${OUT}" "${EPOCHS}" 1000 > "${LOG}" 2>&1
    status=$?
    mins=$(( ($(date +%s) - start) / 60 ))
    if [ ${status} -eq 0 ] && [ -f "${CKPT}" ]; then result="OK"; else result="FAILED(exit ${status})"; fi
    line="$(date '+%F %T') ${POLICY} seed${SEED} ${result} ${mins} min $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)C"
    echo "== ${line}"
    echo "${line}" >> "${SUMMARY}"
  done
done
echo "== queue finished $(date '+%F %T')"
cat "${SUMMARY}"
