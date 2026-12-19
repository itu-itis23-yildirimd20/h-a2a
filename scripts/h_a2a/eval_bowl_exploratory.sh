#!/usr/bin/env bash
# EXPLORATORY (post hoc, not the primary test): H-A2A seeds 0-4 on the same 100 held-out Bowl states with the switch
# threshold lowered from 0.8 (decision_rho 4, as trained and fixed in the proposal) to 0.5 (decision_rho 1).
# No retraining. ~1 h with JOBS=3. Re-run to continue.
#
#   mkdir -p logs && JOBS=3 bash scripts/h_a2a/eval_bowl_exploratory.sh 2>&1 | tee logs/eval_bowl_exploratory.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
mkdir -p logs/eval
JOBS=${JOBS:-3}
RHO=${RHO:-1}
NAME=${NAME:-h_a2a_thr050}
CK="il_outputs/tier1/bowl"
OUT="eval_outputs/tier1/bowl_exploratory"

run_one() {
  local seed=$1
  local name="${NAME}/seed${seed}/heldout"
  local log="logs/eval/exploratory_${NAME}_seed${seed}.log"
  if [ -f "${OUT}/${name}/summary.json" ]; then echo "== skip ${name} (done)"; return 0; fi
  echo "== start ${name} $(date '+%F %T')"
  python scripts/h_a2a/evaluate_variant.py --decision_rho "${RHO}" --ckpt "${CK}/h_a2a/seed${seed}/checkpoints/30.ckpt" \
    --states heldout --out "${OUT}/${name}" >> "${log}" 2>&1
  echo "== end ${name} exit $? $(date '+%F %T') | $(grep -o '"success_release_aware": [0-9.]*' "${OUT}/${name}/summary.json" 2>/dev/null | head -1)"
}
export -f run_one
export OUT CK RHO NAME

echo "== exploratory queue: H-A2A seeds 0-4, decision_rho ${RHO}, ${JOBS} in parallel, start $(date '+%F %T')"
printf "0\n1\n2\n3\n4\n" | xargs -P "${JOBS}" -I{} bash -c 'run_one {}'
echo "== finished $(date '+%F %T')"
python scripts/h_a2a/aggregate_eval.py --root "${OUT}" | tee "${OUT}/results.md"
