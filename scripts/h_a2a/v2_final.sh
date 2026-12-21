#!/usr/bin/env bash
# H-A2A v2, final step (after v2_select.sh picked a candidate on the VALIDATION states):
#   1. trains the winner for seeds 0-4 (seeds already trained are skipped)            ~4 x 72 min
#   2. evaluates the 5 seeds ONCE on the 100 test states (same states as Tier 1)       ~1 h
#   3. compares with Tier 1 (A2A, A2A-Th, H-A2A; seeds 0-4): per-seed rates and exact permutation tests (descriptive,
#      post hoc: v2 was designed after seeing the Tier 1 failure, so these are not the primary test)
#
#   mkdir -p logs && WINNER=h_a2a_v2b bash scripts/h_a2a/v2_final.sh 2>&1 | tee -a logs/v2_final.log
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONPATH="$(pwd)"
export MUJOCO_GL=egl
mkdir -p logs/eval
: "${WINNER:?set WINNER to the candidate chosen on validation, e.g. WINNER=h_a2a_v2b}"
JOBS=${JOBS:-3}
OUT="eval_outputs/v2_final"

if pgrep -f "roboverse_learn/il/train.py" > /dev/null; then
  echo "a training run is still going: wait until it finishes"; exit 1
fi
echo "== 1. train ${WINNER}, seeds 0-4 $(date '+%T')"
SEEDS="0 1 2 3 4" POLICIES="${WINNER}" bash scripts/h_a2a/train_tier2_bowl.sh || { echo "training failed"; exit 1; }

echo "== 2. evaluate on the 100 test states $(date '+%T')"
run_one() {
  local s=$1 name="${WINNER}/seed$1/heldout"
  if [ -f "${OUT}/${name}/summary.json" ]; then echo "== skip ${name} (done)"; return 0; fi
  echo "== start ${name} $(date '+%F %T')"
  python scripts/h_a2a/evaluate.py --ckpt "il_outputs/tier2/bowl/${WINNER}/seed${s}/checkpoints/30.ckpt" --states heldout \
    --out "${OUT}/${name}" >> "logs/eval/v2final_${WINNER}_seed${s}.log" 2>&1
  echo "== end ${name} exit $? $(date '+%F %T') | $(grep -o '"success_release_aware": [0-9.]*' "${OUT}/${name}/summary.json" 2>/dev/null | head -1)"
}
export -f run_one
export OUT WINNER
printf "0\n1\n2\n3\n4\n" | xargs -P "${JOBS}" -I{} bash -c 'run_one {}'

echo "== 3. comparison $(date '+%T')"
python scripts/h_a2a/aggregate_eval.py --root "${OUT}" | tee "${OUT}/results.md"
python - <<PY | tee -a "${OUT}/results.md"
import json, pathlib, sys
sys.path.insert(0, "scripts/h_a2a")
from aggregate_eval import permutation_test
def rates(root, method):
    r = []
    for s in range(5):
        f = pathlib.Path(root) / method / f"seed{s}" / "heldout" / "episodes.jsonl"
        rows = [json.loads(l) for l in open(f)]
        r.append(sum(x["success_release_aware"] for x in rows) / len(rows))
    return r
v2 = rates("${OUT}", "${WINNER}")
print("\n## ${WINNER} vs Tier 1 (release-aware success, 100 test states, seeds 0-4; post hoc, descriptive)")
print(f"${WINNER}: {[round(x, 2) for x in v2]} mean {sum(v2)/5:.3f}")
for m in ("h_a2a", "a2a", "a2a_th"):
    t = rates("eval_outputs/tier1/bowl", m)
    d, p1, p2 = permutation_test(t, v2)
    print(f"vs {m}: {[round(x, 2) for x in t]} mean {sum(t)/5:.3f} | difference {d:+.3f} | exact permutation p two-sided {p2:.4f}")
PY
echo "== done $(date '+%F %T')"
