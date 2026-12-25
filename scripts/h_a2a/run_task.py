"""
Train and evaluate a list of methods and seeds on one task, resumable. Made for Colab: every finished piece is copied to a
results folder (Google Drive), and a restarted session continues where the last one stopped.

    python scripts/h_a2a/run_task.py --task stack_cube --methods a2a h_a2a_v3 --seeds 0 1 2 3 4 --store /content/drive/MyDrive/h-a2a

Per run: 30 epochs x 250 optimizer steps of batch 32 (the proposal's protocol, final epoch, no checkpoint selection), then
the 100 test states. A2A checkpoints are evaluated twice: as they are, and with thresholded fingers ("<method>_th").

    <store>/data/<task>_<gripper>.zarr.tar        training data, collected once
    <store>/runs/<task>/<method>/seed<k>/         slim checkpoint (EMA weights only) and training log
    <store>/eval/<task>/<method>/seed<k>/<split>/ summary.json, episodes.jsonl, config.json, episodes.tar (per-step logs)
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from task_sim import ROOT, SPECS

HERE = pathlib.Path(__file__).resolve().parent
EPOCHS = 30


def sh(cmd, log=None, env=None):
    """Run a command, output to a log file; on failure show the end of the log and stop."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "HYDRA_FULL_ERROR": "1", "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"), **(env or {})}
    if log is None:
        subprocess.run(cmd, check=True, cwd=ROOT, env=env)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        print("".join(open(log, errors="replace").readlines()[-30:]))
        sys.exit(f"FAILED ({code}): {' '.join(map(str, cmd))}\nfull log: {log}")


def store_copy(src: pathlib.Path, dst: pathlib.Path):
    """Copy through a temporary name, so an interrupted session never leaves a half file that looks finished."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def get_data(task, gripper, store, jobs) -> pathlib.Path:
    zarr = ROOT / "data_policy" / f"h_a2a_{task}_{gripper}.zarr"
    tar = store / "data" / f"{task}_{gripper}.zarr.tar"
    if zarr.exists():
        return zarr
    zarr.parent.mkdir(exist_ok=True)
    if tar.exists():
        print(f"== data: unpacking {tar}", flush=True)
        subprocess.run(["tar", "xf", tar, "-C", zarr.parent], check=True)
        return zarr
    print(f"== data: replaying the demonstrations of {task} ({jobs} processes)", flush=True)
    sh([sys.executable, HERE / "collect_task.py", "--task", task, "--gripper", gripper, "--jobs", str(jobs)], ROOT / "logs" / f"collect_{task}_{gripper}.log")
    info = json.loads(zarr.with_suffix(".json").read_text())
    print(f"== data: kept {info['kept']} of {info['replayed']} demonstrations, {info['frames']} frames", flush=True)
    local = zarr.with_suffix(".tar")
    subprocess.run(["tar", "cf", local, "-C", zarr.parent, zarr.name, zarr.with_suffix(".json").name], check=True)
    store_copy(local, tar)
    local.unlink()
    return zarr


def slim_checkpoint(src: pathlib.Path, dst: pathlib.Path):
    """Keep what evaluation needs: the config and the EMA weights (about a quarter of the full file)."""
    import dill
    import torch

    payload = torch.load(open(src, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
    payload["state_dicts"] = {"ema_model": payload["state_dicts"]["ema_model"]}
    torch.save(payload, open(dst, "wb"), pickle_module=dill)


def train_command(task, zarr, seed, epochs, out, args, extra=()):
    return [
        sys.executable, "roboverse_learn/il/train.py", "--config-name=default_runner.yaml", f"train_config={args.train_config}",
        f"task_name={SPECS[task].task}", f"dataset_config.zarr_path={zarr}", f"train_config.training_params.seed={seed}",
        f"train_config.training_params.num_epochs={epochs}", f"train_config.training_params.device={args.device}",
        "logging.mode=disabled", f"hydra.run.dir={out}", f"checkpoint.save_root_dir={out}", "train_enable=True", "eval_enable=False",
        *args.override, *extra,
    ]


def train(task, method, seed, zarr, store, args) -> pathlib.Path:
    rel = pathlib.Path("runs") / task / method / f"seed{seed}"
    local, kept = ROOT / "il_outputs" / "multi" / rel / "slim.ckpt", store / rel / "slim.ckpt"
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    if kept.exists():
        store_copy(kept, local)
        return local
    out = local.parent
    log = out / "train.log"
    t0 = time.time()
    print(f"== train {task} {method} seed {seed} ({time.strftime('%H:%M')}), log: {log}", flush=True)
    sh(train_command(task, zarr, seed, args.epochs, out, args), log, {"policy_name": method})
    full = out / "checkpoints" / f"{args.epochs}.ckpt"
    slim_checkpoint(full, local)
    full.unlink()
    store_copy(local, kept)
    store_copy(log, kept.with_name("train.log"))
    print(f"== trained in {(time.time() - t0) / 60:.0f} min", flush=True)
    return local


def preflight(task, methods, zarr, args):
    """Train every method for a moment and roll one out, so that errors show up in minutes; then estimate the total time."""
    tmp = ROOT / "il_outputs" / "multi" / "preflight"
    shutil.rmtree(tmp, ignore_errors=True)
    wall = {}
    for method in methods:
        for steps in (10, 50):
            t0 = time.time()
            sh(train_command(task, zarr, 0, 1, tmp / method, args, [f"train_config.training_params.max_train_steps={steps * args.micro}", "train_config.training_params.max_val_steps=2"]), tmp / f"{method}.log", {"policy_name": method})
            wall[steps] = time.time() - t0
        per_step = (wall[50] - wall[10]) / 40
        hours = per_step * 250 * args.epochs / 3600
        print(f"== preflight {method}: {per_step:.2f} s per step, about {hours:.1f} h per training, {hours * len(args.seeds):.1f} h for {len(args.seeds)} seeds", flush=True)
    t0 = time.time()
    sh([sys.executable, HERE / "evaluate_task.py", "--task", task, "--ckpt", tmp / methods[-1] / "checkpoints" / "1.ckpt", "--split", "dev", "--out", tmp / "eval", "--episodes", "0:1", "--device", args.device], tmp / "eval.log")
    row = json.loads(open(tmp / "eval" / "episodes.jsonl").readline())
    print(f"== preflight rollout: {row['steps']} steps in {row['wall_s']} s (simulator {row['sim_ms_mean']:.0f} ms per step). Preflight OK", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)


def evaluate(task, method, seed, ckpt, threshold, store, args):
    name = method + ("_th" if threshold else "")
    rel = pathlib.Path("eval") / task / name / f"seed{seed}" / args.split
    if (store / rel / "summary.json").exists():
        return
    out = ROOT / "eval_outputs" / "multi" / rel
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = [sys.executable, HERE / "evaluate_task.py", "--task", task, "--ckpt", ckpt, "--split", args.split, "--out", out, "--device", args.device]
    base += ["--gripper_threshold"] if threshold else []
    n, k = args.episodes, args.eval_jobs
    cuts = [round(i * n / k) for i in range(k + 1)]
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
    procs = []
    for i in range(k):
        f = open(out / f"eval_{i}.log", "w")
        procs.append(subprocess.Popen([*map(str, base), "--episodes", f"{cuts[i]}:{cuts[i + 1]}"], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    from evaluate import summarize
    from evaluate_task import read_rows

    rows = read_rows(out)
    if any(codes) or len(rows) != n:
        print("".join(open(out / "eval_0.log", errors="replace").readlines()[-30:]))
        sys.exit(f"FAILED: evaluation of {name} seed {seed}: exit codes {codes}, {len(rows)}/{n} episodes")
    (out / "summary.json").write_text(json.dumps(summarize(rows), indent=2))
    subprocess.run(["tar", "cf", out / "episodes.tar", "-C", out, "episodes"], check=True)
    for f in ("episodes.tar", "episodes.jsonl", "config.json", "summary.json"):  # summary last: it marks the run as finished
        store_copy(out / f, store / rel / f)
    print(f"== {task} {name} seed {seed}: success {json.loads((out / 'summary.json').read_text())['success_release_aware']:.2f} ({(time.time() - t0) / 60:.0f} min)", flush=True)


def table(store, task, split):
    import numpy as np

    print(f"\n{task}, {split} states: success rate per seed")
    for d in sorted((store / "eval" / task).glob("*")):
        v = {int(p.parts[-3].removeprefix("seed")): json.loads(p.read_text())["success_release_aware"] for p in d.glob(f"seed*/{split}/summary.json")}
        if v:
            x = [v[k] for k in sorted(v)]
            print(f"  {d.name:14s} mean {np.mean(x):.3f}  std {np.std(x, ddof=1) if len(x) > 1 else 0:.3f}  " + "  ".join(f"s{k} {v[k]:.2f}" for k in sorted(v)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(SPECS), required=True)
    ap.add_argument("--methods", nargs="+", default=["a2a", "h_a2a_v3"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--gripper", choices=["recorded", "threshold", "motion"], default="motion")
    ap.add_argument("--store", type=pathlib.Path, required=True)
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)), help="simulator processes for data and evaluation")
    ap.add_argument("--eval_jobs", type=int)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--train_config", default="default_train", help="laptop_6gb on GPUs with less than 14 GB")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--override", action="append", default=[], help="extra hydra override for training")
    ap.add_argument("--preflight", action="store_true", help="only collect the data, test every step briefly and estimate the time")
    args = ap.parse_args()
    args.micro = 4 if args.train_config == "laptop_6gb" else 1  # micro-batches per optimizer step
    args.eval_jobs = args.eval_jobs or args.jobs
    suffix = "" if args.gripper == "motion" else f"_{args.gripper}"
    if suffix:  # results of other data versions never mix with the main ones
        args.store = args.store.with_name(args.store.name + suffix)
    zarr = get_data(args.task, args.gripper, args.store, args.jobs)
    if args.preflight:
        return preflight(args.task, args.methods, zarr, args)
    for seed in args.seeds:
        for method in args.methods:
            ckpt = train(args.task, method, seed, zarr, args.store, args)
            evaluate(args.task, method, seed, ckpt, False, args.store, args)
            if method in ("a2a", "a2a_os"):
                evaluate(args.task, method, seed, ckpt, True, args.store, args)
        table(args.store, args.task, args.split)
    print("\nALL DONE")


if __name__ == "__main__":
    main()
