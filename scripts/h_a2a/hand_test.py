"""
How good is the hand alone? The arm follows a path that is known to work, the policy decides only when the gripper opens and closes and
how far.

A normal rollout fails when the arm or the hand fails. Here the arm cannot fail: every episode is a demonstration moved to new object
positions (demo_augment.py; on Stack Cube a demonstration that was not used for training), replayed once with the right gripper commands
and kept only if the task succeeds. A perfect hand therefore reaches 100%. The policy sees what the robot sees, as in a normal rollout,
its finger targets are executed and its arm targets are replaced by the path.

    python scripts/h_a2a/hand_test.py --task bowl --ckpt eval_outputs/state_study/ckpt/bowl/h_a2a_v5__motion__seed0.pt --policy h_a2a_v5

That is the version for the policies of state_study.py, which read object poses.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import state_study as study
from demo_augment import HandIK, move_demo
from task_sim import ARM, ROBOT, ROOT, SPECS, action_matrix, load_traj, make_env, trim_still_tail

from roboverse_learn.il.policies.h_a2a.gripper_commands import command_targets

SEEDS = {"dev": 7770, "test": 20261226}
EXTRA_STEPS = 20  # the path's last arm target is held this long, for a hand that opens late


def make_paths(task: str, split: str, n: int, env) -> list[dict]:
    """n episodes on which the right hand succeeds: {"state": initial state, "path": (T, 9) targets, "demo": number}."""
    spec = SPECS[task]
    init, actions = load_traj(env, spec.traj)

    def demo(i):
        x = action_matrix(actions[i])
        x[:, :2] = command_targets(x[:, :2], "motion")
        return trim_still_tail(x)

    def works(state, path):
        return bool(study.replay(env, spec, state, path, path)["chk"][-1])

    if spec.boxes is None:
        numbers = range(*(spec.test_demos if split == "test" else spec.dev_demos))
        out = [{"state": init[i], "path": demo(i), "demo": i} for i in numbers]
        return [x for x in out if works(x["state"], x["path"])][:n]
    rng, ik = np.random.default_rng(SEEDS[split]), HandIK(env)
    starts = np.array([[float(s["robots"][ROBOT]["dof_pos"][j]) for j in ARM] for s in init])
    arm = starts.mean(0), starts.std(0), starts.min(0), starts.max(0)
    good = [i for i in range(*spec.demos) if works(init[i], demo(i))]
    out = []
    while len(out) < n:
        i = good[len(out) % len(good)]
        moved = move_demo(ik, spec, init[i], demo(i), rng, arm)
        if moved is not None and works(*moved):
            out.append({"state": moved[0], "path": moved[1], "demo": i})
    return out


def load_paths(task: str, split: str, env, n: int = 100) -> list[dict]:
    file = ROOT / "eval_outputs" / "hand_test" / f"{task}_{split}{n}.pkl"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(make_paths(task, split, n, env)))
        os.replace(tmp, file)
    return pickle.loads(file.read_bytes())


class OnPath(study.ChunkActor):
    """The policy with its arm targets replaced by a path."""

    path = None

    def __call__(self, q, o, t):
        a = super().__call__(q, o, t).copy()
        a[2:] = self.path[min(t, len(self.path) - 1), 2:]
        return a


def evaluate(policy, spec, env, paths, fingers=None):
    actor, rows = OnPath(policy, fingers), []
    for x in paths:
        actor.reset()
        actor.path = x["path"]
        rows.append(study.diagnose(study.rollout(env, spec, x["state"], actor, len(x["path"]) + EXTRA_STEPS), spec))
    kinds = [r["failure"] for r in rows if r["failure"]]
    return {
        "episodes": len(rows),
        "success": float(np.mean([r["ok"] for r in rows])),
        "failures": {k: kinds.count(k) for k in sorted(set(kinds))},
        "closes": float(np.mean([r["closes"] for r in rows])),
        "per_episode": [int(r["ok"]) for r in rows],
    }


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(SPECS), required=True)
    ap.add_argument("--policy", required=True, help="a policy_config name")
    ap.add_argument("--ckpt", type=pathlib.Path, required=True, help="weights written by state_study.py")
    ap.add_argument("--modes", nargs="+", default=["full", "flow", "flow_th", "flow_motion"], help="gripper outputs of an H-A2A v5 checkpoint; _th: A2A-Th, _motion: A2A-M")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--width", type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    spec = SPECS[a.task]
    env = make_env(spec, camera=False)
    paths = load_paths(a.task, a.split, env)
    state, _ = env.reset(states=[paths[0]["state"]])
    n_obj = len(study.observe(state, spec)[1])
    policy = study.load_policy(a.policy, a.ckpt, n_obj, a.width, ())
    out = ROOT / "eval_outputs" / "state_study" / "hand" / a.split / a.task / f"{a.ckpt.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    several = hasattr(policy, "gripper_output")
    for mode in a.modes if several else ["raw"]:
        if mode in res:
            continue
        t0 = time.time()
        output, _, fingers = mode.partition("_")
        if several:
            policy.gripper_output = output
        res[mode] = evaluate(policy, spec, env, paths, fingers or None)
        out.write_text(json.dumps(res))
        print(f"{a.task} {a.ckpt.stem} {mode}: hand alone {res[mode]['success']:.2f} {res[mode]['failures']} closes {res[mode]['closes']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    os._exit(0)  # metasim handlers can hang on close


if __name__ == "__main__":
    main()
