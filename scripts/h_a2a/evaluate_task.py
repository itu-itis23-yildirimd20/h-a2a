"""
Closed-loop image evaluation for any task of task_sim.py. Same protocol, logs and metrics as evaluate.py (Bowl);
"bowl" / "plate" in the logs stand for the task's grasped object and target.

    python scripts/h_a2a/evaluate_task.py --task stack_cube --ckpt <ckpt> --split test --out eval_outputs/multi/stack_cube/a2a/seed0/test
    ... --gripper_threshold          A2A-Th: closed iff the predicted finger target is below 0.02 m
    ... --gripper_motion             A2A-M: closes and opens when the predicted finger targets start to move, for objects of any width
    ... --gripper_output flow        the A2A inside an H-A2A v5 checkpoint (with --gripper_threshold: its A2A-Th, with --gripper_motion: its A2A-M)
    ... --alone hand                 the arm follows a path that is known to work, the policy moves only the fingers (hand_or_arm.py)
    ... --alone arm                  the policy moves only the arm, the fingers switch by themselves at the right moment (hand_or_arm.py)
    ... --episodes 0:25              part of the states (several processes may share one --out)

Success: the task checker holds after a commanded close and, where the task ends with a release, both measured fingers are
open. The Stack Cube demonstrations end while the cube is held, so no release is required there.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import evaluate as ev
import numpy as np
from demo_augment import HandIK
from hand_or_arm import EXTRA_STEPS, RightFingers, solutions
from task_sim import JOINTS, ROBOT, ROOT, SPECS, load_traj, make_env, state_file


def read_rows(out: pathlib.Path) -> list[dict]:
    path = out / "episodes.jsonl"
    rows = {r["episode"]: r for r in map(json.loads, open(path))} if path.exists() else {}
    return [rows[k] for k in sorted(rows)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(SPECS), required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["test", "dev", "demos"], default="test")
    ap.add_argument("--episodes", help="a:b, positions within the split (default: all)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--settle_steps", type=int, default=10)
    rule = ap.add_mutually_exclusive_group()
    rule.add_argument("--gripper_threshold", action="store_true")
    rule.add_argument("--gripper_motion", action="store_true")
    ap.add_argument("--gripper_output", choices=["full", "scene", "path", "flow"], help="h_a2a_v5: which of its networks moves the fingers (h_a2a_v5_policy.py)")
    ap.add_argument("--alone", choices=["hand", "arm"])
    ap.add_argument("--video_every", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch

    os.chdir(ROOT)
    spec = SPECS[args.task]
    args.max_step = spec.max_step
    if not torch.cuda.is_available():
        args.device = "cpu"
    (args.out / "episodes").mkdir(parents=True, exist_ok=True)
    env = make_env(spec, camera=True, device=args.device)
    runner, info = ev.load_policy_runner(args.ckpt, env.scenario, args.device, args.out, task=spec.task)
    if args.gripper_output:
        assert hasattr(runner.policy, "gripper_output"), "this policy has only one gripper output"
        runner.policy.gripper_output = args.gripper_output
    path, (lo, hi) = state_file(spec, args.split)
    init = load_traj(env, path)[0][lo:hi]
    a, b = map(int, args.episodes.split(":")) if args.episodes else (0, len(init))
    known = solutions(args.task, args.split) if args.alone else None
    assert args.alone != "arm" or not spec.pick_event, "the arm alone is only defined for tasks with one grasp"
    ik = HandIK(env) if args.alone == "arm" else None
    done = {r["episode"] for r in read_rows(args.out)}
    if done:  # an interrupted evaluation continues, but only with the same checkpoint
        before = json.loads((args.out / "config.json").read_text())["ckpt"]
        assert before == str(args.ckpt), f"{args.out} holds episodes of {before}, not of {args.ckpt}"

    obs, _ = env.reset(states=[init[a]])
    args._grip_fn, grip = ev.grip_point_fn(obs.robots[ROBOT].body_names)
    config = {k: str(v) for k, v in vars(args).items() if not k.startswith("_")} | {"states_file": path, "range": [lo, hi], "checkpoint": info, "grip_point": grip, "poses": spec.objects}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    for ep in range(a, min(b, len(init))):
        if ep in done or (known and known[ep] is None):
            continue
        parts = {}
        if args.alone == "hand":
            parts["arm_path"] = known[ep]["path"]
            args.max_step = len(known[ep]["path"]) + EXTRA_STEPS
        elif args.alone == "arm":
            parts["right_fingers"] = RightFingers(ik, known[ep])
        t0 = time.time()
        video = bool(args.video_every) and ep % args.video_every == 0
        log, frames = ev.run_episode(env, runner, init[ep], list(JOINTS), [0, 1], args, video, spec.grasped, spec.target, spec.needs_release, spec.objects, **parts)
        m = {"episode": ep, **ev.episode_metrics(log, [0, 1], args.settle_steps), "wall_s": round(time.time() - t0, 1)}
        np.savez_compressed(args.out / "episodes" / f"{ep:04d}.npz", **log)
        if frames:
            import imageio.v2 as iio

            (args.out / "videos").mkdir(exist_ok=True)
            iio.mimwrite(str(args.out / "videos" / f"{ep:04d}.mp4"), frames, fps=20)
        with open(args.out / "episodes.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        print(f"[eval] ep {ep:3d} {'OK' if m['success_release_aware'] else 'FAIL ' + str(m['failure'])} steps {m['steps']} {m['wall_s']} s", flush=True)
    rows = read_rows(args.out)
    (args.out / "summary.json").write_text(json.dumps(ev.summarize(rows), indent=2))
    print(f"[eval] {args.task} {args.split}: {len(rows)} episodes, success {np.mean([r['success_release_aware'] for r in rows]):.3f}", flush=True)
    os._exit(0)  # metasim handlers can hang on close


if __name__ == "__main__":
    main()
