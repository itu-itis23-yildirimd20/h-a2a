"""
Which part of a policy fails, the hand or the arm? A normal rollout fails when either of them fails, so each is tried with the other one
replaced by a part that is known to work. For every start state of a split there is one path of the arm that solves the task from exactly
this start with the right gripper commands: the nearest demonstration, moved to the object positions of the start (demo_augment.py), or on
Stack Cube the demonstration that the start comes from.

    hand alone   The arm follows the known path, the policy moves only the fingers. The path does not wait for the hand, so a switch that
                 comes late can fail here although the arm of a normal rollout would wait for it.
    arm alone    The policy moves the arm, the fingers switch by themselves at the right moment (RightFingers). This is the success that no
                 hand can improve on with this arm. Only for tasks with one grasp, not for Stove + Pan.

    python scripts/h_a2a/hand_or_arm.py --task bowl --split test      only looks for the known paths (minutes, stored for later runs)
    python scripts/h_a2a/hand_or_arm.py --task bowl --ckpt eval_outputs/state_study/ckpt/bowl/h_a2a_v5__motion__seed0.pt --policy h_a2a_v5

The second form tests a policy of state_study.py, which reads object poses. Policies with cameras: evaluate_task.py --alone hand (or arm).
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
from demo_augment import HandIK, shift_path, shift_start
from task_sim import ARM, ROBOT, ROOT, SPECS, action_matrix, load_traj, make_env, state_file, trim_still_tail

from roboverse_learn.il.policies.h_a2a.gripper_commands import command_targets

EXTRA_STEPS = 20  # the last target of a known path is held this long, for a hand that opens late
TRIES = 20  # demonstrations tried per start, nearest first
STILL = 0.0005  # m in 3 steps: less than this is "does not come closer any more"
REACH, PLACE = 0.03, 0.06  # m: how much farther than in the known path a grasp or a release may be
OPEN, CLOSED = 0.04, 0.0


def object_xy(state: dict, name: str) -> np.ndarray:
    return np.array([float(x) for x in state["objects"][name]["pos"][:2]])


def arm_start(state: dict) -> np.ndarray:
    return np.array([float(np.ravel(state["robots"][ROBOT]["dof_pos"][j])[0]) for j in ARM])


def known_solution(ik, path: np.ndarray, log: dict) -> dict:
    """A path that works, how far the hand is from the object when it closes for the last time, and where the object is when it opens."""
    closed, switches = path[:, 0] < 0.02, []
    for t in np.flatnonzero(np.diff(np.r_[False, closed])):
        if switches and t - switches[-1] < 12:  # taken back at once
            switches.pop()
        else:
            switches.append(int(t))
    grasp, release = ([t for t in switches if closed[t] == x] for x in (True, False))
    hand = ik.pose(log["q"][grasp[-1], 2:])[0]
    return {"path": path, "reach": float(np.linalg.norm(hand - log["obj"][grasp[-1], :3])), "place": log["obj"][release[-1], :3] if release else None}


def find_solutions(task: str, split: str, env) -> list[dict | None]:
    spec = SPECS[task]
    demos, actions = load_traj(env, spec.traj)
    file, (first, last) = state_file(spec, split)
    starts = load_traj(env, file)[0][first:last]
    ik = HandIK(env)

    def demo(i):
        x = action_matrix(actions[i])
        x[:, :2] = command_targets(x[:, :2], "motion")
        return trim_still_tail(x)

    def solve(state, path):
        log = study.replay(env, spec, state, path, path)
        return known_solution(ik, path, log) if log["chk"][-1] else None

    if spec.boxes is None:  # the start states are those of demonstrations
        return [solve(state, demo(i)) for state, i in zip(starts, range(first, last))]
    good = [i for i in range(*spec.demos) if solve(demos[i], demo(i))]

    def candidates(start):
        shifts = {i: {n: object_xy(start, n) - object_xy(demos[i], n) for n in spec.boxes} for i in good}
        for i in sorted(good, key=lambda i: max(np.abs(v).max() for v in shifts[i].values()))[:TRIES]:
            path = shift_path(ik, spec, demo(i), shifts[i])
            if path is not None:
                yield shift_start(path, arm_start(start) - arm_start(demos[i]))

    return [next(filter(None, (solve(state, p) for p in candidates(state))), None) for state in starts]


def solutions_file(task: str, split: str) -> pathlib.Path:
    return ROOT / "eval_outputs" / "hand_or_arm" / f"{task}_{split}.pkl"


def solutions(task: str, split: str, env=None) -> list[dict | None]:
    """The known solution of every start state of a split, None where no demonstration could be made to work. Looks for them once."""
    file = solutions_file(task, split)
    if not file.exists():
        found = find_solutions(task, split, env or make_env(SPECS[task], camera=False))
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(found))
        os.replace(tmp, file)
    return pickle.loads(file.read_bytes())


class RightFingers:
    """
    Fingers that switch at the right moment for whatever the arm does. They close when the hand no longer comes closer to the object and is
    about as close as at the grasp of the known solution, and open when the object no longer comes closer to the place where that solution
    lets it go. One grasp per episode.
    """

    def __init__(self, ik, known: dict):
        self.ik, self.known = ik, known
        self.closed, self.finished, self.wait, self.seen = False, False, 0, []

    def __call__(self, q: np.ndarray, position: np.ndarray) -> float:
        """q: (9,) measured joints, position: (3,) of the grasped object. Returns the target of both fingers."""
        place = self.known["place"]
        if self.wait:
            self.wait -= 1
        elif not self.finished and not (self.closed and place is None):
            if self.closed:
                distance, near = np.linalg.norm(position - place), PLACE
            else:
                distance, near = np.linalg.norm(self.ik.pose(q[2:])[0] - position), self.known["reach"] + REACH
            self.seen.append(distance)
            if distance < near and len(self.seen) > 3 and self.seen[-4] - distance < STILL:
                self.finished, self.closed, self.wait, self.seen = self.closed, not self.closed, 10, []
        return CLOSED if self.closed else OPEN


class HandAlone(study.ChunkActor):
    """The policy with its arm targets replaced by a known path."""

    path = None

    def __call__(self, q, o, t):
        a = super().__call__(q, o, t).copy()
        a[2:] = self.path[min(t, len(self.path) - 1), 2:]
        return a


class ArmAlone(study.ChunkActor):
    """The policy with its finger targets replaced by RightFingers."""

    right = None

    def __call__(self, q, o, t):
        a = super().__call__(q, o, t).copy()
        a[:2] = self.right(q, o[:3])
        return a


def evaluate(policy, spec, env, starts, known, part, fingers=None):
    """part: "hand" or "arm", the one that the policy moves."""
    actor, rows, ik = (HandAlone if part == "hand" else ArmAlone)(policy, fingers), [], HandIK(env)
    for state, solution in zip(starts, known):
        if solution is None:
            continue
        actor.reset()
        if part == "hand":
            actor.path = solution["path"]
        else:
            actor.right = RightFingers(ik, solution)
        steps = len(solution["path"]) + EXTRA_STEPS if part == "hand" else spec.max_step
        rows.append(study.diagnose(study.rollout(env, spec, state, actor, steps), spec))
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
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--policy", help="a policy_config name")
    ap.add_argument("--ckpt", type=pathlib.Path, help="weights written by state_study.py")
    ap.add_argument("--modes", nargs="+", default=["full", "flow", "flow_th", "flow_motion"], help="gripper outputs of an H-A2A v5 checkpoint; _th: A2A-Th, _motion: A2A-M")
    ap.add_argument("--width", type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    spec = SPECS[a.task]
    env = make_env(spec, camera=False)
    t0 = time.time()
    known = solutions(a.task, a.split, env)
    print(f"{a.task} {a.split}: a known path for {sum(x is not None for x in known)} of {len(known)} starts ({time.time() - t0:.0f}s)", flush=True)
    if a.ckpt:
        file, (first, last) = state_file(spec, a.split)
        starts = load_traj(env, file)[0][first:last]
        state, _ = env.reset(states=[starts[0]])
        policy = study.load_policy(a.policy, a.ckpt, len(study.observe(state, spec)[1]), a.width, ())
        out = ROOT / "eval_outputs" / "state_study" / "alone" / a.split / a.task / f"{a.ckpt.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        res = json.loads(out.read_text()) if out.exists() else {}
        several = hasattr(policy, "gripper_output")
        jobs = [("hand", mode) for mode in (a.modes if several else ["raw"])]
        if not spec.pick_event:  # every output of a checkpoint has the same arm
            jobs.append(("arm", "flow" if several else "raw"))
        for part, mode in jobs:
            if f"{part} {mode}" in res:
                continue
            t0 = time.time()
            output, _, fingers = mode.partition("_")
            if several:
                policy.gripper_output = output
            r = res[f"{part} {mode}"] = evaluate(policy, spec, env, starts, known, part, fingers or None)
            out.write_text(json.dumps(res))
            print(f"{a.task} {a.ckpt.stem} {mode}: {part} alone {r['success']:.2f} {r['failures']} closes {r['closes']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    sys.stdout.flush()
    os._exit(0)  # metasim handlers can hang on close


if __name__ == "__main__":
    main()
