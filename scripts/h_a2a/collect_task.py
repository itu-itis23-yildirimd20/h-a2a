"""
Replay a task's demonstrations in MuJoCo with the camera and write the training zarr directly.

Differences from collect_bowl.sh + build_bowl_zarr.sh (kept for the first-stage Bowl results):
  * --gripper chooses the finger targets that are executed and stored: "recorded" (as released), "threshold" or "motion"
    (binary commands recovered from the recorded finger positions, see policies/h_a2a/gripper_commands.py)
  * a demonstration is kept when the task success still holds at its end (with an open gripper where the task needs it)
  * the motionless end of a demonstration is cut (Stack Cube files are padded to 248 steps)
  * same camera, lights and reset as evaluate_task.py, frames stored without video compression
  * several worker processes
  * --copies adds episodes made from the same demonstrations, e.g. for new object positions with --move (demo_augment.py)
  * --lost stores finger positions instead of the executed commands: the ones in the file on the LIBERO tasks, whose files have nothing
    else, and the measured ones of the next step on Stack Cube. Images, joints and arm targets are the same with and without it.

    python scripts/h_a2a/collect_task.py --task stack_cube --gripper motion --jobs 4
    -> data_policy/h_a2a_stack_cube_motion.zarr (+ .json with one line per replay)
    python scripts/h_a2a/collect_task.py --task stove_pan --copies 4 --move --variant moved4 --jobs 4
    -> data_policy/h_a2a_stove_pan_motion_moved4.zarr
    python scripts/h_a2a/collect_task.py --task bowl --lost --jobs 4
    -> data_policy/h_a2a_bowl_motion_lost.zarr
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
from demo_augment import Augment, episodes, finger_positions
from task_sim import ROOT, SPECS, action_dict, fingers_open, load_traj, make_env, observe

EXTRA_STEPS = 10  # the last target is held this long, so the recording ends with a settled scene


def zarr_path(task: str, gripper: str, variant: str | None = None, lost: bool = False) -> pathlib.Path:
    return ROOT / "data_policy" / f"h_a2a_{task}_{gripper}{'_lost' if lost else ''}{'_' + variant if variant else ''}.zarr"


def replay(env, spec, init_state, labels, executed, lost=False):
    """Execute one episode and hold its last target for EXTRA_STEPS: frames, measured joints, labels and success per step."""
    obs, _ = env.reset(states=[init_state])
    rgb, state, act, ok, closed = [], [], [], [], False
    for t in range(len(executed) + EXTRA_STEPS):
        i = min(t, len(executed) - 1)
        rgb.append(obs.cameras["camera0"].rgb[0].cpu().numpy().astype(np.uint8))
        state.append(observe(obs, spec)[0])
        act.append(labels[i])
        obs, _, suc, _, _ = env.step(action_dict(executed[i]))
        closed |= bool(executed[i][0] < 0.02)
        ok.append(bool(suc[0]) and closed and (fingers_open(observe(obs, spec)[0]) or not spec.needs_release))
    state, act = np.array(state, np.float32), np.array(act, np.float32)
    if lost and spec.has_commands:
        act[:, :2] = finger_positions(state)
    return {"rgb": np.moveaxis(np.stack(rgb), -1, 1), "state": state, "action": act}, ok[-1]


def worker(args, part: pathlib.Path):
    spec = SPECS[args.task]
    env = make_env(spec, camera=True)
    init, actions = load_traj(env, spec.traj)
    lo, hi = args.demos or spec.demos
    augment = Augment(args.copies, args.move, args.arm_std, args.max_delay)
    t0 = time.time()
    numbers = range(lo + args.worker, hi, args.jobs)
    for row, log in episodes(env, spec, init, actions, numbers, args.gripper, augment, lambda *x: replay(env, spec, *x, args.lost), lost=args.lost and not spec.has_commands):
        if log is not None:
            np.savez(part / f"{row['copy']:03d}_{row['demo']:04d}.npz", **log)
        with open(part / f"log_{args.worker}.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"demo {row['demo']:4d} copy {row['copy']} {'kept' if row['kept'] else 'dropped'} {row['steps']} steps {time.time() - t0:.1f} s", flush=True)
        t0 = time.time()
    sys.stdout.flush()
    os._exit(0)  # metasim handlers can hang on close


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(SPECS), required=True)
    ap.add_argument("--gripper", choices=["recorded", "threshold", "motion"], default="motion")
    ap.add_argument("--lost", action="store_true", help="store finger positions instead of the executed gripper commands")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--demos", type=int, nargs=2, help="index range (default: the task's training demonstrations)")
    ap.add_argument("--copies", type=int, default=0, help="new episodes per demonstration (demo_augment.py)")
    ap.add_argument("--move", action="store_true", help="new object positions and arm starts in the new episodes")
    ap.add_argument("--arm_std", type=float, default=0.0, help="disturbance of the executed arm targets in the new episodes, rad")
    ap.add_argument("--max_delay", type=int, default=0, help="gripper switches of the new episodes come up to this many steps late")
    ap.add_argument("--variant", help="name of this data version")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--part", type=pathlib.Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.worker is not None:
        return worker(args, args.part)
    assert bool(args.copies) == bool(args.variant or args.out), "a data set with new episodes needs its own name (--variant), and only that one"

    import zarr

    out = args.out or zarr_path(args.task, args.gripper, args.variant, args.lost)
    part = out.with_suffix(".parts")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    cmd = [sys.executable, __file__, "--task", args.task, "--gripper", args.gripper, "--jobs", str(args.jobs), "--part", str(part)]
    cmd += ["--copies", str(args.copies), "--arm_std", str(args.arm_std), "--max_delay", str(args.max_delay)]
    cmd += ["--move"] * args.move + ["--lost"] * args.lost
    cmd += ["--demos", *map(str, args.demos)] if args.demos else []
    # the first worker downloads missing assets alone (parallel downloads of one file lock each other out)
    procs = [subprocess.Popen([*cmd, "--worker", "0"])]
    while procs[0].poll() is None and not (part / "log_0.jsonl").exists():
        time.sleep(1)
    procs += [subprocess.Popen([*cmd, "--worker", str(w)]) for w in range(1, args.jobs)]
    codes = [p.wait() for p in procs]
    if any(codes):
        sys.exit(f"worker failed, exit codes {codes}")

    rows = sorted((json.loads(x) for f in part.glob("log_*.jsonl") for x in open(f)), key=lambda r: (r["copy"], r["demo"], r["trial"]))
    lo, hi = args.demos or SPECS[args.task].demos
    clean = [r["demo"] for r in rows if r["copy"] == 0]
    assert SPECS[args.task].moved_only or clean == list(range(lo, hi)), "some demonstrations were not replayed"
    kept = len({r["demo"] for r in rows if r["kept"]})
    shutil.rmtree(out, ignore_errors=True)
    root = zarr.group(str(out))
    comp = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)
    data, ends, n = root.create_group("data"), [], 0
    for r in rows:
        if not r["kept"]:
            continue
        ep = np.load(part / f"{r['copy']:03d}_{r['demo']:04d}.npz")
        for key, src, dtype in (("head_camera", "rgb", "uint8"), ("state", "state", "float32"), ("action", "action", "float32")):
            v = ep[src]
            if key not in data:
                data.create_dataset(key, shape=(0, *v.shape[1:]), chunks=(100, *v.shape[1:]), dtype=dtype, compressor=comp)
            data[key].append(v)
        n += len(ep["action"])
        ends.append(n)
    root.create_group("meta").create_dataset("episode_ends", data=np.array(ends, np.int64), compressor=comp)
    info = {"task": args.task, "gripper": args.gripper, "lost": args.lost, "variant": args.variant, "replayed": hi - lo, "kept": kept, "episodes": len(ends), "frames": n, "demos": rows}
    out.with_suffix(".json").write_text(json.dumps(info))
    shutil.rmtree(part)
    print(f"wrote {out}: kept {kept}/{hi - lo} demonstrations, {len(ends)} episodes, {n} frames")


if __name__ == "__main__":
    main()
