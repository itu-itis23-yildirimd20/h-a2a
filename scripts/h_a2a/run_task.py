"""
Train and evaluate a list of methods and seeds on one task, resumable. Made for Colab: every finished piece is copied to a
results folder (Google Drive), and a restarted session continues where the last one stopped.

    python scripts/h_a2a/run_task.py --plan stove_pan --store /content/drive/MyDrive/h-a2a/main_training --reuse /content/drive/MyDrive/h-a2a
    python scripts/h_a2a/run_task.py --plan stove_pan --methods h_a2a_v5 --seeds 0 1 --split dev --store /content/drive/MyDrive/h-a2a
    python scripts/h_a2a/run_task.py --task stack_cube --methods a2a h_a2a_v3 --seeds 0 --split dev --store /content/drive/MyDrive/h-a2a

The first form runs the report's experiments on one task (PLANS below), the second some of its methods and seeds, the third any
other combination. Trainings and rollouts that the folder holds already are not repeated.

Per run: 30 epochs (90 where the plan says so) x 250 optimizer steps of batch 32, final epoch, no checkpoint selection, then
the 100 test states. One training can hold several policies (EVALUATIONS below): A2A checkpoints are evaluated as they are, with
thresholded fingers ("<method>_th") and with fingers that follow the motion rule ("<method>_motion"); H-A2A v5 checkpoints with each gripper
network ("h_a2a_v5_full", the method, and its ablations "h_a2a_v5_scene" and "h_a2a_v5_path") and as the A2A they contain
("h_a2a_v5_flow", "h_a2a_v5_flow_th", "h_a2a_v5_flow_motion").

Where a file holds finger positions instead of gripper commands, H-A2A is the training "h_a2a_v5_commands": the commands that the finger
motion shows take the place of the finger positions, for the arm network as well as for the gripper network. "h_a2a_v5" on the same file is
trained on it as it is. It holds A2A and A2A-Th, which know nothing of commands, and as "_full" the version in which only the gripper
network learns them.

    <store>/data/<task>_<gripper>.zarr.tar        training data, collected once
    <store>/runs/<data>/<method>/seed<k>/         slim checkpoint (EMA weights only), training log, card.json: code version, data, settings, GPU
    <store>/eval/<data>/<method>/seed<k>/<split>/ summary.json, episodes.jsonl, config.json, episodes.tar (per-step logs),
                                                  videos/ (every tenth episode of seed 0)
    <store>/eval/<data>/<method>/seed<k>/<split>_hand/, <split>_arm/   the same with --alone: the policy moves only the fingers, or only
                                                  the arm, and the other part is one that is known to work (hand_or_arm.py)

<data> is the task's name for the normal data, in which the finger targets are gripper commands (recovered from the finger motion where the
file has none). Other versions get their own name: "bowl_lost" has the same images, joints and arm targets as "bowl", but the finger targets
are finger positions, as in RoboVerse's LIBERO files (collect_task.py --lost). "bowl_recorded" for --gripper recorded, where the robot also
executes these positions, and "bowl_recorded_common" / "bowl_motion_common" with --common, where both versions train on the demonstrations
that reach the goal either way. "stove_pan_firm_moved4" adds 4 episodes per demonstration with new object positions (demo_augment.py). Runs
with another training length get a suffix, e.g. "stack_cube_300_90ep".

A finished training is only used if it is the one that would be made now: same settings, same data, same open / closed labels (recipe.py). In
<store> anything else stops the run. --reuse names an earlier results folder: its trainings and their rollouts are copied to <store> if they
pass, and made again if not.

With --overlap the rollouts of a training run while the next training is on the GPU, and the data of the later parts of a plan are
collected during the first training. That needs a GPU with room for both (A100).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import recipe
from task_sim import ROOT, SPECS

HERE = pathlib.Path(__file__).resolve().parent
EPOCHS = 30
POLL = 20  # seconds between two looks at a running training

# H-A2A where the file holds finger positions: the commands read from the finger motion teach the whole policy, A2A's finger targets included.
# With h_a2a_v5 on the same file only the gripper network learns them, and its A2A is the released one. A file with commands needs only h_a2a_v5.
COMMANDS = "h_a2a_v5_commands"
VARIANTS = {COMMANDS: ("h_a2a_v5", ["dataset_config.finger_targets=commands"])}  # name of the results -> (configs/policy_config, options)

# The experiments of the report. Every task runs with right gripper commands, and again on the same demonstrations without them, where the
# finger targets are finger positions. On Bowl these are the two versions of the data that both train on the demonstrations that reach the goal
# either way; on the other tasks the robot executes the right commands in both. Stove + Pan has fingers that do not let the pan turn, Stack
# Cube a smaller start area (task_sim.py). A2A itself is not in the list because every v5 checkpoint contains it.
METHODS = ["h_a2a_v5", "h_a2a_v2b"]  # of --task; a plan names its own
FIRST = "h_a2a_v2b"  # the first H-A2A has its trainings, no new ones are made
RIGHT, LOST = {"methods": ["h_a2a_v5"]}, {"methods": ["h_a2a_v5", COMMANDS]}
RIGHT_FIRST, LOST_FIRST = ({"methods": [*x["methods"], FIRST], "only_reuse": [FIRST]} for x in (RIGHT, LOST))
CHECK = {**RIGHT, "seeds": [0], "policies": ["_full", "_flow", "_flow_th", "_flow_motion"]}
PLANS = {
    "bowl": [{"task": "bowl", "common": "recorded", **RIGHT_FIRST}, {"task": "bowl", "gripper": "recorded", "common": "motion", **LOST_FIRST}],
    "stove_pan": [{"task": "stove_pan_firm", **RIGHT_FIRST}, {"task": "stove_pan_firm", "lost": True, **LOST}],
    "stack_cube": [{"task": "stack_cube_near", **RIGHT}, {"task": "stack_cube_near", "lost": True, **LOST}],
    # Stack Cube with its cubes anywhere on the table: no method finds them there, even with six times the data and a longer training
    "stack_cube_wide": [{"task": "stack_cube_300", "epochs": 90, **RIGHT}],
    # one training without gripper commands on each task that has no such result with cameras yet, to see whether H-A2A is ahead there too.
    # Stack Cube first: whether the arm finds the cubes in the smaller area is the bigger open question. Bowl has its result.
    "lost_commands": [
        {"task": "stack_cube_near", "lost": True, **CHECK},
        {"task": "stove_pan_firm", "lost": True, **CHECK},
    ],
}
# trained method -> what is evaluated from its checkpoint: (suffix of the result folder, options of evaluate_task.py)
A2A_EVALUATIONS = [("", []), ("_th", ["--gripper_threshold"]), ("_motion", ["--gripper_motion"])]
V5_EVALUATIONS = [(f"_{x}", ["--gripper_output", x]) for x in ("full", "scene", "path")] + [(f"_flow{suffix}", ["--gripper_output", "flow", *rule]) for suffix, rule in A2A_EVALUATIONS]
EVALUATIONS = {"a2a": A2A_EVALUATIONS, "a2a_os": A2A_EVALUATIONS, "a2a_noise": A2A_EVALUATIONS, "h_a2a_v5": V5_EVALUATIONS, COMMANDS: V5_EVALUATIONS[:4]}


def rollouts(method, args) -> list[tuple[str, list[str], str | None]]:
    """(suffix, options, part) of everything to try with one training. part: see evaluate(); the parts of --alone come first."""
    policies = [(s, o) for s, o in EVALUATIONS.get(method, [("", [])]) if not args.policies or s in args.policies]
    alone = [(s, o, "hand") for s, o in policies if s not in ("_scene", "_path")]  # not for the ablations
    if not SPECS[args.task].pick_event:
        alone += [(s, o, "arm") for s, o in policies if s == "_flow"]  # one arm test per v5 checkpoint, all its policies have the same arm
    return [x for x in alone if x[2] in args.alone] + [(s, o, None) for s, o in policies]


def sh(cmd, log=None, env=None, watch=None):
    """Run a command, output to a log file; on failure show the end of the log and stop. watch() is called every POLL seconds meanwhile."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "HYDRA_FULL_ERROR": "1", "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"), **(env or {})}
    if log is None:
        subprocess.run(cmd, check=True, cwd=ROOT, env=env)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            while (code := p.poll()) is None:
                try:
                    p.wait(timeout=POLL)
                except subprocess.TimeoutExpired:
                    if watch:
                        watch()
        except BaseException:  # an interrupted session takes the command with it
            p.kill()
            p.wait()
            raise
    if code:
        print("".join(open(log, errors="replace").readlines()[-30:]))
        sys.exit(f"FAILED ({code}): {' '.join(map(str, cmd))}\nfull log: {log}")


class Progress:
    """Every few epochs one line on how far a running training is, read from the step log that the training writes."""

    def __init__(self, log: pathlib.Path, epochs: int, every: int = 10):
        self.log, self.epochs, self.every, self.shown, self.start = log, epochs, every, 0, None

    def finished_epochs(self):
        if not self.log.exists():
            return None
        with open(self.log, "rb") as f:
            f.seek(max(0, self.log.stat().st_size - 2000))
            found = re.findall(rb'"epoch": (\d+)', f.read())
        return int(found[-1]) if found else None

    def __call__(self):
        n = self.finished_epochs()
        if n is None:
            return
        self.start = self.start or time.time()  # the first step, so that loading the data does not count
        if n // self.every > self.shown // self.every:
            self.shown = n
            left = (time.time() - self.start) / n * (self.epochs - n) / 60
            print(f"   {time.strftime('%H:%M')} epoch {n} of {self.epochs}, about {left:.0f} min left", flush=True)


def store_copy(src: pathlib.Path, dst: pathlib.Path):
    """Copy through a temporary name, so an interrupted session never leaves a half file that looks finished."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def room(folder: pathlib.Path, file: pathlib.Path) -> bool:
    """Whether the file fits there and leaves 1 GB for checkpoints."""
    folder.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(folder).free > file.stat().st_size + 1e9


def data_name(task, gripper, common=None, moved=0, lost=False) -> str:
    """Folder name of a data version, so that runs on different data never share a checkpoint or an episode file."""
    name = task if gripper == "motion" and not common else f"{task}_{gripper}" + ("_common" if common else "")
    return name + ("_lost" if lost else "") + (f"_moved{moved}" if moved else "")


def common_subset(src: pathlib.Path, other: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
    """Copy of src with only the demonstrations that other also kept."""
    import numpy as np
    import zarr

    if dst.with_suffix(".json").exists():
        return dst
    info = json.loads(src.with_suffix(".json").read_text())
    both = {r["demo"] for r in json.loads(other.with_suffix(".json").read_text())["demos"] if r["kept"]}
    kept = [r["demo"] for r in info["demos"] if r["kept"]]
    old = zarr.open(str(src), "r")
    ends = old["meta/episode_ends"][:]
    assert len(ends) == len(kept), f"{src}: {len(ends)} episodes, {len(kept)} in the list"
    shutil.rmtree(dst, ignore_errors=True)
    root, new_ends, n = zarr.group(str(dst)), [], 0
    data = root.create_group("data")
    for demo, lo, hi in zip(kept, [0, *ends[:-1]], ends):
        if demo not in both:
            continue
        for key, src_array in old["data"].arrays():
            if key not in data:
                data.create_dataset(key, shape=(0, *src_array.shape[1:]), chunks=src_array.chunks, dtype=src_array.dtype, compressor=src_array.compressor)
            data[key].append(src_array[lo:hi])
        n += int(hi - lo)
        new_ends.append(n)
    root.create_group("meta").create_dataset("episode_ends", data=np.array(new_ends, np.int64))
    rows = [{**r, "kept": r["kept"] and r["demo"] in both} for r in info["demos"]]
    dst.with_suffix(".json").write_text(json.dumps({**info, "kept": len(new_ends), "frames": n, "demos": rows}))
    print(f"== data: {len(new_ends)} demonstrations are in both versions, {n} frames", flush=True)
    return dst


def get_data(task, gripper, store, jobs, moved=0, lost=False, reuse=None) -> pathlib.Path:
    """
    The training data of a task, with `moved` additional episodes per demonstration at new object positions, or with finger positions
    in the place of the gripper commands (lost).
    """
    variant = ("_lost" if lost else "") + (f"_moved{moved}" if moved else "")
    zarr = ROOT / "data_policy" / f"h_a2a_{task}_{gripper}{variant}.zarr"
    tar = store / "data" / f"{task}_{gripper}{variant}.zarr.tar"
    if zarr.exists():
        return zarr
    zarr.parent.mkdir(exist_ok=True)
    if reuse and not tar.exists() and (reuse / "data" / tar.name).exists():  # earlier trainings used this file, so the new ones get the same images
        earlier = reuse / "data" / tar.name
        if room(tar.parent, earlier):
            store_copy(earlier, tar)
        else:
            tar = earlier
    if tar.exists():
        print(f"== data: unpacking {tar}", flush=True)
        subprocess.run(["tar", "xf", tar, "-C", zarr.parent], check=True)
        return zarr
    print(f"== data: replaying the demonstrations of {task} ({jobs} processes)", flush=True)
    more = ["--lost"] * lost + (["--copies", str(moved), "--move", "--variant", f"moved{moved}"] if moved else [])
    sh([sys.executable, HERE / "collect_task.py", "--task", task, "--gripper", gripper, "--jobs", str(jobs), *more], ROOT / "logs" / f"collect_{task}_{gripper}{variant}.log")
    info = json.loads(zarr.with_suffix(".json").read_text())
    print(f"== data: kept {info['kept']} of {info['replayed']} demonstrations, {info['episodes']} episodes, {info['frames']} frames", flush=True)
    local = zarr.with_suffix(".tar")
    subprocess.run(["tar", "cf", local, "-C", zarr.parent, zarr.name, zarr.with_suffix(".json").name], check=True)
    if not room(tar.parent, local):
        print(f"== data: not copied to {store}, too little space there; a new session has to replay the demonstrations again", flush=True)
    else:
        store_copy(local, tar)
    local.unlink()
    return zarr


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.partition("\n")[0] or "no GPU"
    except FileNotFoundError:
        return "no GPU"


def slim_checkpoint(src: pathlib.Path, dst: pathlib.Path):
    """Keep what evaluation needs: the config and the EMA weights (about a quarter of the full file)."""
    import dill
    import torch

    payload = torch.load(open(src, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
    payload["state_dicts"] = {"ema_model": payload["state_dicts"]["ema_model"]}
    torch.save(payload, open(dst, "wb"), pickle_module=dill)


def config_of(method) -> str:
    return VARIANTS.get(method, (method, []))[0]


def train_command(task, method, zarr, seed, epochs, out, args, extra=()):
    return [
        sys.executable, "roboverse_learn/il/train.py", "--config-name=default_runner.yaml", f"train_config={args.train_config}",
        f"task_name={SPECS[task].task}", f"dataset_config.zarr_path={zarr}", f"train_config.training_params.seed={seed}",
        f"train_config.training_params.num_epochs={epochs}", f"train_config.training_params.device={args.device}",
        "logging.mode=disabled", f"hydra.run.dir={out}", f"checkpoint.save_root_dir={out}", "train_enable=True", "eval_enable=False",
        *VARIANTS.get(method, (method, []))[1], *args.override, *extra,
    ]


def eval_folder(args, name, seed, part=None) -> pathlib.Path:
    return pathlib.Path("eval") / args.data / name / f"seed{seed}" / (f"{args.split}_{part}" if part else args.split)


def same_rollouts(folder: pathlib.Path, task, options, args) -> bool:
    """Whether finished rollouts are the ones that evaluate() would make: task, start states, length, gripper rule."""
    if not (folder / "summary.json").exists():
        return False
    then, episodes = json.loads((folder / "config.json").read_text()), json.loads((folder / "summary.json").read_text())["episodes"]
    output = options[options.index("--gripper_output") + 1] if "--gripper_output" in options else None
    now = {"task": task, "split": args.split, "max_step": SPECS[task].max_step, "settle_steps": 10, "gripper_output": output}
    now |= {rule: f"--{rule}" in options for rule in ("gripper_threshold", "gripper_motion")}
    return episodes == args.episodes and all(then.get(k, "False") == str(v) for k, v in now.items())


def use_again(task, method, seed, found, now, zarr, args) -> bool:
    """Take a training and its rollouts over from --reuse, if it is the training that would be made now. found: local copy of its checkpoint."""
    rel = pathlib.Path("runs") / args.data / method / f"seed{seed}"
    old, new = args.reuse / rel, args.store / rel
    store_copy(old / "slim.ckpt", found)
    if why := recipe.differences(found, now, zarr):
        print("\n   ".join([f"== {args.data} {method} seed {seed}: the training in {args.reuse} is not used again", *why]), flush=True)
        return False
    n = 0
    for suffix, options, part in rollouts(method, args):
        folder = eval_folder(args, method + suffix, seed, part)
        if not part and same_rollouts(args.reuse / folder, task, options, args):
            files = [f for f in (args.reuse / folder).rglob("*") if f.is_file()]
            for f in sorted(files, key=lambda f: f.name == "summary.json"):  # summary last: it marks the run as finished
                store_copy(f, args.store / folder / f.relative_to(args.reuse / folder))
            n += 1
    gpu = old / "gpu.txt"
    keep(found, new, recipe.card(zarr, now, gpu.read_text().strip() if gpu.exists() else "unknown", source=str(old)), old / "train.log")
    print(f"== {args.data} {method} seed {seed}: used again from {args.reuse}, same data and settings, with the rollouts of {n} policies", flush=True)
    return True


def keep(ckpt: pathlib.Path, folder: pathlib.Path, card: dict, log: pathlib.Path):
    """Copy a finished training to the results folder, the checkpoint last: it marks the training as finished."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "card.json").write_text(json.dumps(card, indent=2))
    if log.exists():
        store_copy(log, folder / "train.log")
    store_copy(ckpt, folder / "slim.ckpt")


def train(task, method, seed, zarr, store, args) -> pathlib.Path | None:
    """The checkpoint of a training: finished before and still the same training, or made now. None: neither (only_reuse)."""
    rel = pathlib.Path("runs") / args.data / method / f"seed{seed}"
    local, kept = ROOT / "il_outputs" / "multi" / rel / "slim.ckpt", store / rel / "slim.ckpt"
    out = local.parent
    out.mkdir(parents=True, exist_ok=True)
    command, found = train_command(task, method, zarr, seed, args.epochs, out, args), out / "found.ckpt"
    now = recipe.planned(command, config_of(method))
    if kept.exists():
        os.replace(local, found) if local.exists() else store_copy(kept, found)
        if why := recipe.differences(found, now, zarr):
            sys.exit("\n   ".join([f"FAILED: {kept.parent} holds a training that was made in another way. Nothing was changed.", *why]))
        os.replace(found, local)
        return local
    if args.reuse and (args.reuse / rel / "slim.ckpt").exists() and use_again(task, method, seed, found, now, zarr, args):
        os.replace(found, local)
        return local
    if method in args.only_reuse:
        print(f"== {args.data} {method} seed {seed}: no earlier training, left out", flush=True)
        return None
    if left := [f for suffix, _, part in rollouts(method, args) if (f := store / eval_folder(args, method + suffix, seed, part)).exists()]:
        sys.exit(f"FAILED: {left[0]} holds rollouts of a training that is no longer there. Move this folder away, then start again.")
    log = out / "train.log"
    t0 = time.time()
    print(f"== train {args.data} {method} seed {seed} ({time.strftime('%H:%M')}), log: {log}", flush=True)
    steps = out / "logs.json.txt"
    steps.unlink(missing_ok=True)  # of a training that was cut off
    sh(command, log, {"policy_name": config_of(method)}, watch=Progress(steps, args.epochs))
    full = out / "checkpoints" / f"{args.epochs}.ckpt"
    slim_checkpoint(full, local)
    full.unlink()
    keep(local, kept.parent, recipe.card(zarr, now, gpu_name()), log)
    print(f"== trained in {(time.time() - t0) / 60:.0f} min on {gpu_name()}", flush=True)
    return local


def seconds_per_step(log: pathlib.Path) -> float:
    """Speed at the end of a training's progress bar. The slow first steps, which read the data, count little there."""
    found = re.findall(r"Training epoch[^\r\n]*?([\d.]+)(it/s|s/it)", log.read_text(errors="replace"))
    if not found:
        return float("nan")  # an unknown speed must not stop the training
    rate, unit = found[-1]
    return 1 / float(rate) if unit == "it/s" else float(rate)


def preflight(task, methods, zarr, args):
    """Train every method for a moment and roll each of its policies out once, so that errors show up in minutes; estimate the time."""
    tmp = ROOT / "il_outputs" / "multi" / "preflight"
    shutil.rmtree(tmp, ignore_errors=True)
    for method in methods:
        log = tmp / f"{method}.log"
        short = [f"train_config.training_params.max_train_steps={60 * args.micro}", "train_config.training_params.max_val_steps=2"]
        sh(train_command(task, method, zarr, 0, 1, tmp / method, args, short), log, {"policy_name": config_of(method)})
        per_step = seconds_per_step(log) * args.micro
        hours = per_step * 250 * args.epochs / 3600
        print(f"== preflight {method}: {per_step:.2f} s per step, about {hours:.1f} h per training, {hours * len(args.seeds):.1f} h for {len(args.seeds)} seeds", flush=True)
    policies = [(method, *x) for method in methods for x in rollouts(method, args)]
    if args.alone:
        starts = known_starts(task, args)
        print(f"== preflight: a known path of the arm for {len(starts)} of {args.episodes} {args.split} states", flush=True)

    def rollout(policy):
        method, suffix, options, part = policy
        out = tmp / f"eval_{method}{suffix}{f'_{part}' if part else ''}"
        base = [sys.executable, HERE / "evaluate_task.py", "--task", task, "--ckpt", tmp / method / "checkpoints" / "1.ckpt", "--out", out, "--device", args.device, *options]
        which = ["--split", args.split, "--episodes", f"{starts[0]}:{starts[0] + 1}", "--alone", part] if part else ["--split", "dev", "--episodes", "0:1"]
        sh([*base, *which], tmp / f"{out.name}.log")
        return json.loads(open(out / "episodes.jsonl").readline())

    row = rollout(policies[0])  # by itself: the first rollout downloads the objects of the task, and two processes cannot do that at the same time
    with ThreadPoolExecutor(min(3, args.eval_jobs)) as pool:
        for row in pool.map(rollout, policies[1:]):
            pass
    print(f"== preflight rollouts: {len(policies)} policies, {row['steps']} steps in {row['wall_s']} s (simulator {row['sim_ms_mean']:.0f} ms per step). Preflight OK", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)


def known_starts(task, args) -> list[int]:
    """The start states with a known path of the arm. The first call looks for the paths, which takes minutes."""
    from hand_or_arm import solutions, solutions_file

    if not solutions_file(task, args.split).exists():  # in its own process, which frees the simulator afterwards
        sh([sys.executable, HERE / "hand_or_arm.py", "--task", task, "--split", args.split], ROOT / "logs" / f"known_paths_{task}_{args.split}.log")
    return [i for i, x in enumerate(solutions(task, args.split)[: args.episodes]) if x is not None]


def evaluate(task, name, seed, ckpt, options, store, args, part=None):
    """part: None = the whole policy, "hand" or "arm" = only this part of it (hand_or_arm.py)."""
    rel = eval_folder(args, name, seed, part)
    if (store / rel / "summary.json").exists():
        return
    out = ROOT / "eval_outputs" / "multi" / rel
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = [sys.executable, HERE / "evaluate_task.py", "--task", task, "--ckpt", ckpt, "--split", args.split, "--out", out, "--device", args.device]
    base += options
    base += ["--alone", part] if part else ["--video_every", "10"] if seed == 0 else []
    n, k = args.episodes, args.eval_jobs
    expected = len(known_starts(task, args)) if part else n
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
    if any(codes) or len(rows) != expected:
        print("".join(open(out / "eval_0.log", errors="replace").readlines()[-30:]))
        sys.exit(f"FAILED: evaluation of {name} seed {seed}: exit codes {codes}, {len(rows)}/{expected} episodes")
    (out / "summary.json").write_text(json.dumps(summarize(rows), indent=2))
    subprocess.run(["tar", "cf", out / "episodes.tar", "-C", out, "episodes"], check=True)
    for v in sorted((out / "videos").glob("*.mp4")):  # every tenth episode of seed 0, the name says how it ended
        row = next(r for r in rows if r["episode"] == int(v.stem))
        store_copy(v, store / rel / "videos" / f"{v.stem}_{'success' if row['success_release_aware'] else row['failure']}.mp4")
    for f in ("episodes.tar", "episodes.jsonl", "config.json", "summary.json"):  # summary last: it marks the run as finished
        store_copy(out / f, store / rel / f)
    print(f"== {args.data} {name} seed {seed}{f', {part} alone' if part else ''}: success {json.loads((out / 'summary.json').read_text())['success_release_aware']:.2f} ({(time.time() - t0) / 60:.0f} min)", flush=True)


def table(store, data, split):
    import numpy as np

    rows = []
    for d in sorted((store / "eval" / data).glob("*")):
        v = {int(p.parts[-3].removeprefix("seed")): json.loads(p.read_text())["success_release_aware"] for p in d.glob(f"seed*/{split}/summary.json")}
        if v:
            x = [v[k] for k in sorted(v)]
            rows.append(f"  {d.name:24s} mean {np.mean(x):.3f}  std {np.std(x, ddof=1) if len(x) > 1 else 0:.3f}  " + "  ".join(f"s{k} {v[k]:.2f}" for k in sorted(v)))
    if rows:
        states, _, part = split.partition("_")
        print("\n".join([f"\n{data}, {states} states: success rate per seed{f', {part} alone' if part else ''}", *rows]), flush=True)


def runs(args) -> list[argparse.Namespace]:
    """The parts of a plan, or the one run that the options describe."""
    parts = PLANS[args.plan] if args.plan else [{}]
    out = [argparse.Namespace(**{**vars(args), **part}) for part in parts]
    for a in out:
        a.data = data_name(a.task, a.gripper, a.common, a.moved, a.lost) + (f"_{a.epochs}ep" if a.epochs != EPOCHS else "")
        planned = a.methods or METHODS
        a.methods = [x for x in args.methods or planned if x in planned]
        a.seeds = [x for x in args.seeds if x in a.seeds]
        a.policies = getattr(a, "policies", None)  # None: all that the training holds
        a.only_reuse = getattr(a, "only_reuse", [])
    return out


def training_data(args) -> pathlib.Path:
    zarr = get_data(args.task, args.gripper, args.store, args.jobs, args.moved, args.lost, args.reuse)
    if args.common:
        zarr = common_subset(zarr, get_data(args.task, args.common, args.store, args.jobs, reuse=args.reuse), zarr.with_name(f"h_a2a_{args.data}_{args.common}.zarr"))
    return zarr


def try_out(method, seed, ckpt, args):
    """All rollouts of one training and the table so far."""
    for suffix, options, part in rollouts(method, args):
        evaluate(args.task, method + suffix, seed, ckpt, options, args.store, args, part)
    for split in (*(f"{args.split}_{part}" for part in args.alone), args.split):
        table(args.store, args.data, split)


def at_once(work, *args) -> Future:
    """Stands in for ThreadPoolExecutor.submit when nothing may run next to a training."""
    done = Future()
    done.set_result(work(*args))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--task", choices=list(SPECS))
    what.add_argument("--plan", choices=list(PLANS), help="the experiments of the report on this task, instead of --task, --gripper, --common and --epochs")
    ap.add_argument("--methods", nargs="+", help=f"names of configs/policy_config or {COMMANDS} (default: all of a plan, {' '.join(METHODS)} without one)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--gripper", choices=["recorded", "threshold", "motion"], default="motion")
    ap.add_argument("--common", choices=["recorded", "threshold", "motion"], help="train only on demonstrations that this other version of the commands also kept")
    ap.add_argument("--moved", type=int, default=0, help="additional training episodes per demonstration, with new object positions")
    ap.add_argument("--lost", action="store_true", help="finger targets are finger positions instead of gripper commands, as in RoboVerse's LIBERO files")
    ap.add_argument("--store", type=pathlib.Path, required=True)
    ap.add_argument("--reuse", type=pathlib.Path, help="an earlier results folder: take over its data, and its trainings if they are the same as the planned ones")
    ap.add_argument("--split", choices=["test", "dev", "demos"], default="test", help="demos: the initial states seen in training")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)), help="simulator processes for data and evaluation")
    ap.add_argument("--eval_jobs", type=int)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--train_config", default="default_train", help="laptop_6gb on GPUs with less than 14 GB")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--override", action="append", default=[], help="extra hydra override for training")
    ap.add_argument("--alone", nargs="+", choices=["hand", "arm"], default=[], help="also try these parts of the policies by themselves (hand_or_arm.py)")
    ap.add_argument("--overlap", action="store_true", help="roll a training out while the next one runs, for GPUs with room for both; --preflight then looks at the first part only")
    ap.add_argument("--preflight", action="store_true", help="only collect the data, test every step briefly and estimate the time")
    args = ap.parse_args()
    args.micro = 4 if args.train_config == "laptop_6gb" else 1  # micro-batches per optimizer step
    args.eval_jobs = args.eval_jobs or args.jobs
    parts = runs(args)
    for a in parts:
        assert not (a.moved and a.common), "new object positions and shared demonstrations cannot be combined"
    if args.preflight:
        for a in parts[:1] if args.overlap else parts:
            preflight(a.task, [m for m in a.methods if m not in a.only_reuse], training_data(a), a)
        return
    with ThreadPoolExecutor(1) as side:
        start = side.submit if args.overlap else at_once
        zarrs, tried = [start(training_data, a) for a in parts], []
        for seed in args.seeds:  # seeds outside, so that an unfinished plan still has every method on equal terms
            for a, zarr in zip(parts, zarrs):
                for method in a.methods if seed in a.seeds else []:
                    for x in filter(Future.done, tried):
                        x.result()  # an error in the rollouts stops the run here, not after the last training
                    if ckpt := train(a.task, method, seed, zarr.result(), a.store, a):
                        tried.append(start(try_out, method, seed, ckpt, a))
        for x in tried:
            x.result()
    print("\nALL DONE")


if __name__ == "__main__":
    main()
