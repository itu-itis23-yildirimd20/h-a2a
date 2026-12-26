"""
Replay demonstrations open-loop without cameras and count how many reach the goal, for each way of reading the gripper:

    recorded    finger targets as released (for LIBERO files: the finger position measured one step later)
    threshold   closed iff the first finger target < 0.02
    motion      closed / open from the direction the fingers move (policies/h_a2a/gripper_commands.py)

    python scripts/h_a2a/replay_gripper.py --task bowl                       # 41, 50, 50 of 50
    python scripts/h_a2a/replay_gripper.py --task libero_90.<name>           # any other registered task

"reached" = the task checker held at some step; "at the end" = it still held after the last step. Needs no GPU
(Bowl: about 0.6 s per replay on one CPU core; --jobs splits the replays over processes).
Results: eval_outputs/replay_gripper/<task>.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from task_sim import ROBOT, ROOT, SPECS, action_dict, action_matrix, load_traj, make_env

EXTRA_STEPS = 20  # the last target is held this long


def replay(env, init_state, actions, max_step: int) -> tuple[bool, bool]:
    env.reset(states=[init_state])
    reached = holds = False
    for t in range(min(max_step, len(actions) + EXTRA_STEPS)):
        _, _, success, _, _ = env.step(action_dict(actions[min(t, len(actions) - 1)]))
        holds = bool(success[0])
        reached |= holds
    return reached, holds


def any_task_env(name: str):
    """A registered task without cameras: (environment, trajectory path)."""
    from metasim.task.registry import get_task_class

    if name in SPECS:
        return make_env(SPECS[name], camera=False), SPECS[name].traj
    cls = get_task_class(name)
    # some tasks name a folder that was not released (Open Drawer: libero90_ground)
    cls.traj_filepath = cls.traj_filepath.replace("/libero90_ground/", "/libero90/")
    env = cls(cls.scenario.update(robots=[ROBOT], simulator="mujoco", num_envs=1, headless=True, cameras=[]), device="cpu")
    return env, env.traj_filepath


def worker(args):
    """Replay every --jobs-th demonstration in every mode, one JSON line per replay on stdout."""
    from roboverse_learn.il.policies.h_a2a.gripper_commands import command_targets

    env, traj = any_task_env(args.task)
    init, actions = load_traj(env, traj)
    for i in range(args.demos[0] + args.worker, min(args.demos[1], len(actions)), args.jobs):
        for mode in args.modes:
            A = action_matrix(actions[i])
            A[:, :2] = command_targets(A[:, :2], mode)
            reached, holds = replay(env, init[i], A, args.max_step)
            print(json.dumps({"replay": i, "mode": mode, "reached": reached, "at_the_end": holds}), flush=True)
    os._exit(0)  # metasim handlers can hang on close


def main():
    from roboverse_learn.il.policies.h_a2a.gripper_commands import MODES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help=f"{', '.join(SPECS)} or a RoboVerse registry name")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--demos", type=int, nargs=2, default=(0, 50), help="index range")
    ap.add_argument("--max_step", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker is not None:
        return worker(args)

    cmd = [sys.executable, __file__, *sys.argv[1:], "--worker"]
    procs = [subprocess.Popen([*cmd, str(w)], stdout=subprocess.PIPE, text=True) for w in range(args.jobs)]
    lines = [line for p in procs for line in p.communicate()[0].splitlines()]
    assert all(p.returncode == 0 for p in procs), "a worker stopped with an error, see above"
    rows = sorted((json.loads(x) for x in lines if x.startswith('{"replay"')), key=lambda r: r["replay"])
    out = {}
    for mode in args.modes:
        r = [x for x in rows if x["mode"] == mode]
        out[mode] = {
            "demos": len(r),
            "reached": sum(x["reached"] for x in r),
            "at_the_end": sum(x["at_the_end"] for x in r),
            "failed": [x["replay"] for x in r if not x["reached"]],
        }
        print(f"{args.task} {mode:9s} reached {out[mode]['reached']}/{len(r)}, at the end {out[mode]['at_the_end']}/{len(r)}")
    path = ROOT / "eval_outputs" / "replay_gripper" / f"{args.task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
