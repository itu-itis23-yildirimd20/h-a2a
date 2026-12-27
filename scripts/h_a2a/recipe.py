"""
Is a finished training the one that would be made now?

A results folder names the data and the method of a training, nothing else. That is not enough when the code has changed since, or when
trainings of an earlier folder are used again (run_task.py --reuse). differences() compares what a checkpoint itself records with what
run_task.py would do now:

    settings   everything in the configuration that can reach the weights: network, losses, optimizer, batch size, epochs, seed
    data       mean, standard deviation, minimum and maximum of the 9 joints and the 9 targets, which every checkpoint keeps for its
               normalization. Other demonstrations or other finger targets change them.
    labels     the rule that tells H-A2A v5 open from closed. Checkpoints from before this was a setting used the 0.02 m rule. They count as
               equal if both rules give the same label at every step of the data, as they do when the finger targets are commands.

card() is the same information for people and for analyze_tasks.py, stored next to the checkpoint as card.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # for roboverse_learn: run_task.py works without PYTHONPATH and sets it only for the programs it starts
    sys.path.append(str(ROOT))
# where files are, what is printed, and the settings of another evaluation script: no influence on the weights
IGNORED = ("checkpoint.", "logging.", "multi_run.", "eval_", "train_enable", "exp_name", "name", "dataset_config.zarr_path", "train_config.training_params.device")
LABELS, TARGETS = "policy_config.gripper_labels", "dataset_config.finger_targets"
BEFORE = {LABELS: "threshold", TARGETS: "recorded"}  # what the code did before the setting existed
TOLERANCE = 1e-4  # metres or radians: far above rounding, far below the change of the mean by one other demonstration


def flat(tree: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in tree.items():
        out |= flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: v}
    return out


def settings(cfg) -> dict:
    from omegaconf import OmegaConf

    return {k: v for k, v in flat(OmegaConf.to_container(cfg, resolve=True)).items() if not k.startswith(IGNORED)}


def planned(command: list, method: str) -> dict:
    """The settings of a training command (run_task.train_command) without running it."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)  # as in train.py
    overrides = [x for x in map(str, command) if "=" in x and not x.startswith(("--", "hydra."))]
    before = os.environ.get("policy_name")
    os.environ["policy_name"] = method
    try:
        with initialize_config_dir(str(ROOT / "roboverse_learn/il/configs"), version_base="1.3"):
            return settings(compose("default_runner", overrides=overrides))
    finally:
        os.environ.pop("policy_name")
        if before is not None:
            os.environ["policy_name"] = before


def read(zarr_path) -> dict[str, np.ndarray]:
    import zarr

    root = zarr.open(str(zarr_path), "r")
    return {"action": root["data/action"][:], "state": root["data/state"][:], "ends": root["meta/episode_ends"][:]}


def learned(data: dict, now: dict) -> np.ndarray:
    """(N, 9) targets that A2A learns: those of the file, or with commands in the place of its finger positions."""
    from roboverse_learn.il.policies.h_a2a.gripper_commands import with_commands

    return with_commands(data["action"], data["ends"]) if now.get(TARGETS) == "commands" else data["action"]


def labels_that_differ(data: dict) -> int:
    """Steps at which the 0.02 m rule and the motion rule disagree."""
    from roboverse_learn.il.policies.h_a2a.gripper_commands import episode_commands
    from roboverse_learn.il.policies.h_a2a.labels import THRESHOLD

    fingers = data["action"][:, :2]
    return int((episode_commands(fingers, data["ends"]) != (fingers[:, 0] < THRESHOLD)).sum())


def differences(ckpt: pathlib.Path, now: dict, zarr_path) -> list[str]:
    """What separates the finished training `ckpt` from the planned one, in words. Empty: training again would give the same weights."""
    import dill
    import torch

    payload = torch.load(open(ckpt, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
    then, weights, data, out = settings(payload["cfg"]), payload["state_dicts"]["ema_model"], read(zarr_path), []
    for k in sorted(then.keys() | now.keys()):
        a, b = then.get(k, BEFORE.get(k)), now.get(k, BEFORE.get(k))
        if a == b:
            continue
        if k == LABELS:
            n = labels_that_differ(data)
            out += [f'open / closed learned with the rule "{a}", now "{b}": {n:,} of {len(data["action"]):,} labels differ'] if n else []
        else:
            out.append(f"{k} was {a}, now {b}")
    for name, key in (("targets", "action"), ("joints", "agent_pos")):
        x = (learned(data, now) if key == "action" else data["state"]).astype(np.float64)
        for stat, value in (("mean", x.mean(0)), ("std", x.std(0, ddof=1)), ("min", x.min(0)), ("max", x.max(0))):
            d = float(np.abs(weights[f"normalizer.params_dict.{key}.input_stats.{stat}"].numpy() - value).max())
            if d > TOLERANCE:
                out.append(f"trained on other data: the {stat} of the {name} differs by {d:.4f}")
    return out


def code_version() -> str:
    done = subprocess.run(["git", "log", "-1", "--format=%h"], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() or "unknown"


def card(zarr_path: pathlib.Path, now: dict, gpu: str, source: str | None = None) -> dict:
    """source: the folder of an earlier training that is used again."""
    data, info = read(zarr_path), pathlib.Path(zarr_path).with_suffix(".json")
    demos = [r["demo"] for r in json.loads(info.read_text())["demos"] if r["kept"]] if info.exists() else None
    return {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "code": code_version(),
        "gpu": gpu,
        "used_again_from": source,
        "data": pathlib.Path(zarr_path).stem,
        "data_sha256": hashlib.sha256(b"".join(data[k].tobytes() for k in ("action", "state", "ends"))).hexdigest(),
        "episodes": len(data["ends"]),
        "frames": len(data["action"]),
        "demonstrations": demos,
        "settings": now,
    }
