#!/usr/bin/env bash
# Tier 2 Pick-Place Bowl closed-loop evaluation: the 8 Tier 2 models (h_a2a_rho1, h_a2a_fullhist, a2a_bce, a2a_os;
# seeds 0 and 1) on the same 100 held-out states as Tier 1, plus a2a_os with the thresholded gripper (A2A-Th on the
# A2A+OS checkpoints). Same protocol as eval_tier1_bowl.sh. ~2 h with JOBS=3. Re-run to continue.
#
#   mkdir -p logs && JOBS=3 bash scripts/h_a2a/eval_tier2_bowl.sh 2>&1 | tee logs/eval_tier2_bowl.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
mkdir -p logs/eval
JOBS=${JOBS:-3}
SEEDS=${SEEDS:-"0 1"}
CK="il_outputs/tier2/bowl"
OUT="eval_outputs/tier2/bowl"
HELDOUT="roboverse_data/trajs/libero90/libero_90_kitchen_scene1_put_the_black_bowl_on_the_plate_traj_heldout100_v2.pkl"
[ -f "${HELDOUT}" ] || python scripts/h_a2a/make_heldout_states.py

jobs_file=$(mktemp)
POLICIES=${POLICIES:-"h_a2a_rho1 h_a2a_fullhist a2a_bce a2a_os"}   # e.g. POLICIES="h_a2a_lambda05 h_a2a_lambda20 h_a2a_rho8" SEEDS="0"
for S in ${SEEDS}; do
  for P in ${POLICIES}; do
    echo "${P}/seed${S}/heldout ${CK}/${P}/seed${S}/checkpoints/30.ckpt heldout" >> "${jobs_file}"
  done
done
if [[ " ${POLICIES} " == *" a2a_os "* ]]; then
  for S in ${SEEDS}; do
    echo "a2a_os_th/seed${S}/heldout ${CK}/a2a_os/seed${S}/checkpoints/30.ckpt heldout --gripper_threshold" >> "${jobs_file}"
  done
fi

run_job() {
  local name=$1 ckpt=$2 states=$3; shift 3
  local log="logs/eval/tier2_$(echo "${name}" | tr '/' '_').log"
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
