#!/usr/bin/env bash
# Tier 1 Bowl closed-loop evaluation queue (overnight). Order = priority:
#   1. A2A and H-A2A, seeds 0-4, on the 100 held-out states        (primary test: 10 models)
#   2. A2A-Th (A2A checkpoints, thresholded gripper), seeds 0-4      (held-out states)
#   3. A2A, seeds 0-4, on the 50 seen states                         (does A2A reproduce on its own states?)
# JOBS evaluations run in parallel (default 3; set from eval_check.sh's timing). Finished episodes are kept:
# running the script again continues where it stopped. At the end: aggregate_eval.py writes the results table.
#
#   mkdir -p logs && JOBS=3 bash scripts/h_a2a/eval_tier1_bowl.sh 2>&1 | tee logs/eval_tier1_bowl.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
mkdir -p logs/eval
JOBS=${JOBS:-3}
SEEDS=${SEEDS:-"0 1 2 3 4"}
CK="il_outputs/tier1/bowl"
OUT="eval_outputs/tier1/bowl"
HELDOUT="roboverse_data/trajs/libero90/libero_90_kitchen_scene1_put_the_black_bowl_on_the_plate_traj_heldout100_v2.pkl"
[ -f "${HELDOUT}" ] || python scripts/h_a2a/make_heldout_states.py

# job line: <name> <checkpoint> <states> <extra flags>
jobs_file=$(mktemp)
for S in ${SEEDS}; do
  echo "a2a/seed${S}/heldout ${CK}/a2a/seed${S}/checkpoints/30.ckpt heldout" >> "${jobs_file}"
  echo "h_a2a/seed${S}/heldout ${CK}/h_a2a/seed${S}/checkpoints/30.ckpt heldout" >> "${jobs_file}"
done
for S in ${SEEDS}; do
  echo "a2a_th/seed${S}/heldout ${CK}/a2a/seed${S}/checkpoints/30.ckpt heldout --gripper_threshold" >> "${jobs_file}"
done
for S in ${SEEDS}; do
  echo "a2a/seed${S}/seen ${CK}/a2a/seed${S}/checkpoints/30.ckpt seen" >> "${jobs_file}"
done

run_job() {
  local name=$1 ckpt=$2 states=$3; shift 3
  local log="logs/eval/$(echo "${name}" | tr '/' '_').log"
  if [ -f "${OUT}/${name}/summary.json" ]; then echo "== skip ${name} (done)"; return 0; fi
  echo "== start ${name} $(date '+%F %T')"
  python scripts/h_a2a/evaluate.py --ckpt "${ckpt}" --states "${states}" --out "${OUT}/${name}" "$@" >> "${log}" 2>&1
  local st=$?
  echo "== end ${name} exit ${st} $(date '+%F %T') | $(grep -o '"success_release_aware": [0-9.]*' "${OUT}/${name}/summary.json" 2>/dev/null | head -1)"
}
export -f run_job
export OUT

echo "== queue: $(wc -l < "${jobs_file}") runs, ${JOBS} in parallel, start $(date '+%F %T')"
xargs -P "${JOBS}" -L 1 bash -c 'run_job "$@"' _ < "${jobs_file}"
rm -f "${jobs_file}"
echo "== queue finished $(date '+%F %T')"
python scripts/h_a2a/aggregate_eval.py --root "${OUT}" | tee "${OUT}/results.md"
