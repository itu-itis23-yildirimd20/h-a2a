#!/usr/bin/env bash
# H-A2A v2 selection (post hoc, documented as such). ~4.5 h, GPU must be free.
#   1. 50 VALIDATION states (seed 20261221), separate from the 100 test states (seed 20261213): selection never sees
#      the test states
#   2. trains the three v2 candidates, seed 0 (h_a2a_v2a: stop-grad; h_a2a_v2b: dropout + label smoothing;
#      h_a2a_v2c: all three), all without oversampling. The fourth candidate, plain rho=1, exists already
#      (Tier 2 h_a2a_rho1 seed 0)
#   3. closed loop on the validation states: the four candidates + references (A2A, A2A-Th, H-A2A; seed 0)
# Pick the candidate with the highest release-aware success on validation; then train its seeds 1-4 and evaluate
# once on the test states (README "H-A2A v2").
#
#   mkdir -p logs && bash scripts/h_a2a/v2_select.sh 2>&1 | tee -a logs/v2_select.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
mkdir -p logs/eval
JOBS=${JOBS:-3}

if pgrep -f "roboverse_learn/il/train.py" > /dev/null; then
  echo "a training run is still going (pgrep train.py): wait until it finishes, then start this again"; exit 1
fi

VAL="roboverse_data/trajs/libero90/libero_90_kitchen_scene1_put_the_black_bowl_on_the_plate_traj_val50_v2.pkl"
echo "== 1. validation states $(date '+%T')"
[ -f "${VAL}" ] && echo "exists: ${VAL}" || python scripts/h_a2a/make_heldout_states.py --n 50 --seed 20261221 --out "${VAL}"

echo "== 2. train candidates (seed 0) $(date '+%T')"
SEEDS="0" POLICIES="h_a2a_v2a h_a2a_v2b h_a2a_v2c" bash scripts/h_a2a/train_tier2_bowl.sh || { echo "training failed"; exit 1; }

echo "== 3. closed loop on the validation states $(date '+%T')"
OUT="eval_outputs/v2_select"
jobs_file=$(mktemp)
for c in h_a2a_v2a h_a2a_v2b h_a2a_v2c h_a2a_rho1; do
  echo "${c}/seed0/val il_outputs/tier2/bowl/${c}/seed0/checkpoints/30.ckpt" >> "${jobs_file}"
done
echo "h_a2a/seed0/val il_outputs/tier1/bowl/h_a2a/seed0/checkpoints/30.ckpt" >> "${jobs_file}"
echo "a2a/seed0/val il_outputs/tier1/bowl/a2a/seed0/checkpoints/30.ckpt" >> "${jobs_file}"
echo "a2a_th/seed0/val il_outputs/tier1/bowl/a2a/seed0/checkpoints/30.ckpt --gripper_threshold" >> "${jobs_file}"

run_job() {
  local name=$1 ckpt=$2; shift 2
  if [ -f "${OUT}/${name}/summary.json" ]; then echo "== skip ${name} (done)"; return 0; fi
  echo "== start ${name} $(date '+%F %T')"
  python scripts/h_a2a/evaluate.py --ckpt "${ckpt}" --states_file "${VAL}" --out "${OUT}/${name}" "$@" \
    >> "logs/eval/v2select_$(echo "${name}" | tr '/' '_').log" 2>&1
  echo "== end ${name} exit $? $(date '+%F %T') | $(grep -o '"success_release_aware": [0-9.]*' "${OUT}/${name}/summary.json" 2>/dev/null | head -1)"
}
export -f run_job
export OUT VAL
xargs -P "${JOBS}" -L 1 bash -c 'run_job "$@"' _ < "${jobs_file}"
rm -f "${jobs_file}"
echo "== finished $(date '+%F %T')"
python scripts/h_a2a/aggregate_eval.py --root "${OUT}" | tee "${OUT}/results.md"
