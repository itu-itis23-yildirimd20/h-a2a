"""
Replay a task's demonstrations in MuJoCo with the camera and write the training zarr directly.

Differences from collect_bowl.sh + build_bowl_zarr.sh (kept for the first-stage Bowl results):
  * --gripper chooses the finger targets that are executed and stored: "recorded" (as released), "threshold" or "motion"
    (binary commands recovered from the recorded finger positions, see policies/h_a2a/gripper_commands.py)
  * a demonstration is kept when the task success still holds at its end (with an open gripper where the task needs it)
  * the motionless end of a demonstration is cut (Stack Cube files are padded to 248 steps)
  * same camera, lights and reset as evaluate_task.py, frames stored without video compression
  * several worker processes

    python scripts/h_a2a/collect_task.py --task stack_cube --gripper motion --jobs 4
    -> data_policy/h_a2a_stack_cube_motion.zarr (+ .json with one line per demonstration)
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
from task_sim import ROOT, SPECS, action_dict, action_matrix, fingers_open, load_traj, make_env, observe, trim_still_tail

EXTRA_STEPS = 10  # the last target is held this long, so the recording ends with a settled scene


def zarr_path(task: str, gripper: str) -> pathlib.Path:
    return ROOT / "data_policy" / f"h_a2a_{task}_{gripper}.zarr"


def replay(env, spec, init_state, actions):
    obs, _ = env.reset(states=[init_state])
    rgb, state, act, ok, closed = [], [], [], [], False
    for t in range(len(actions) + EXTRA_STEPS):
        a = actions[min(t, len(actions) - 1)]
        rgb.append(obs.cameras["camera0"].rgb[0].cpu().numpy().astype(np.uint8))
        state.append(observe(obs, spec)[0])
        act.append(a)
        obs, _, suc, _, _ = env.step(action_dict(a))
        closed |= bool(a[0] < 0.02)
        ok.append(bool(suc[0]) and closed and (fingers_open(observe(obs, spec)[0]) or not spec.needs_release))
    return np.stack(rgb), np.array(state, np.float32), np.array(act, np.float32), np.array(ok)


def worker(args, part: pathlib.Path):
    from roboverse_learn.il.policies.h_a2a.gripper_commands import command_targets

    spec = SPECS[args.task]
    env = make_env(spec, camera=True)
    init, actions = load_traj(env, spec.traj)
    lo, hi = args.demos or spec.demos
    for i in range(lo + args.worker, hi, args.jobs):
        A = action_matrix(actions[i])
        A[:, :2] = command_targets(A[:, :2], args.gripper)
        A = trim_still_tail(A)
        t0 = time.time()
        rgb, state, act, ok = replay(env, spec, init[i], A)
        row = {"demo": i, "steps": len(act), "success_any": bool(ok.any()), "kept": bool(ok[-1])}
        if row["kept"]:
            np.savez(part / f"{i:04d}.npz", rgb=np.moveaxis(rgb, -1, 1), state=state, action=act)
        with open(part / f"log_{args.worker}.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"demo {i:4d} {'kept' if row['kept'] else 'dropped'} {len(act)} steps {time.time() - t0:.1f} s", flush=True)
    sys.stdout.flush()
    os._exit(0)  # metasim handlers can hang on close


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(SPECS), required=True)
    ap.add_argument("--gripper", choices=["recorded", "threshold", "motion"], default="motion")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--demos", type=int, nargs=2, help="index range (default: the task's training demonstrations)")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--part", type=pathlib.Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.worker is not None:
        return worker(args, args.part)

    import zarr

    out = args.out or zarr_path(args.task, args.gripper)
    part = out.with_suffix(".parts")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    cmd = [sys.executable, __file__, "--task", args.task, "--gripper", args.gripper, "--jobs", str(args.jobs), "--part", str(part)]
    if args.demos:
        cmd += ["--demos", *map(str, args.demos)]
    # the first worker downloads missing assets alone (parallel downloads of one file lock each other out)
    procs = [subprocess.Popen([*cmd, "--worker", "0"])]
    while procs[0].poll() is None and not (part / "log_0.jsonl").exists():
        time.sleep(1)
    procs += [subprocess.Popen([*cmd, "--worker", str(w)]) for w in range(1, args.jobs)]
    codes = [p.wait() for p in procs]
    if any(codes):
        sys.exit(f"worker failed, exit codes {codes}")

    rows = sorted((json.loads(x) for f in part.glob("log_*.jsonl") for x in open(f)), key=lambda r: r["demo"])
    lo, hi = args.demos or SPECS[args.task].demos
    assert [r["demo"] for r in rows] == list(range(lo, hi)), "some demonstrations were not replayed"
    shutil.rmtree(out, ignore_errors=True)
    root = zarr.group(str(out))
    comp = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)
    data, ends, n = root.create_group("data"), [], 0
    for r in rows:
        if not r["kept"]:
            continue
        ep = np.load(part / f"{r['demo']:04d}.npz")
        for key, src, dtype in (("head_camera", "rgb", "uint8"), ("state", "state", "float32"), ("action", "action", "float32")):
            v = ep[src]
            if key not in data:
                data.create_dataset(key, shape=(0, *v.shape[1:]), chunks=(100, *v.shape[1:]), dtype=dtype, compressor=comp)
            data[key].append(v)
        n += len(ep["action"])
        ends.append(n)
    root.create_group("meta").create_dataset("episode_ends", data=np.array(ends, np.int64), compressor=comp)
    info = {"task": args.task, "gripper": args.gripper, "replayed": len(rows), "success_any": sum(r["success_any"] for r in rows), "kept": len(ends), "frames": n, "demos": rows}
    out.with_suffix(".json").write_text(json.dumps(info))
    shutil.rmtree(part)
    print(f"wrote {out}: kept {len(ends)}/{len(rows)} demonstrations, {n} frames")


if __name__ == "__main__":
    main()
