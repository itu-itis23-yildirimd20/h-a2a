"""
evaluate.py with an evaluation-only change to H-A2A's switch decision (EXPLORATORY, post hoc).

--decision_rho R: switch when 1 - p(k=0) > R/(1+R). The trained models use R = 4 (threshold 0.8, fixed in the proposal);
R = 1 gives threshold 0.5 (argmax-like, no correction for oversampling). No retraining, same checkpoints and states.
Report these runs apart from the primary test: the threshold was chosen after seeing the test results.
Every other argument is passed to evaluate.py unchanged.

    python scripts/h_a2a/evaluate_variant.py --decision_rho 1 --ckpt il_outputs/tier1/bowl/h_a2a/seed0/checkpoints/30.ckpt \
        --states heldout --out eval_outputs/tier1/bowl_exploratory/h_a2a_thr050/seed0/heldout
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402


def patch_decision(decision_rho: float):
    original = E.load_policy_runner

    def load(ckpt_path, scenario, device, out_dir):
        runner, info = original(ckpt_path, scenario, device, out_dir)
        if not hasattr(runner.policy, "decision_rho"):
            raise SystemExit(f"{ckpt_path} has no decision_rho (not an H-A2A event-head policy)")
        info["decision_rho_trained"] = float(runner.policy.decision_rho)
        runner.policy.decision_rho = float(decision_rho)
        info["decision_rho_eval"] = float(decision_rho)
        info["switch_threshold_eval"] = float(decision_rho) / (1.0 + float(decision_rho))
        info["exploratory"] = True
        print(f"[variant] decision_rho {info['decision_rho_trained']} -> {decision_rho} "
              f"(switch threshold {info['switch_threshold_eval']:.3f})", flush=True)
        return runner, info

    E.load_policy_runner = load


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--decision_rho", type=float, required=True)
    args, rest = ap.parse_known_args()
    patch_decision(args.decision_rho)
    sys.argv = [sys.argv[0]] + rest
    E.main()


if __name__ == "__main__":
    main()
