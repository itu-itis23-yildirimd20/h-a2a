"""A finished training counts as the planned one only with the same settings, the same data and the same open / closed labels."""

import json
import os
import pathlib
import subprocess
import sys

import dill
import numpy as np
import pytest
import torch
import zarr
from omegaconf import OmegaConf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/h_a2a"))
import recipe  # noqa: E402
import run_task  # noqa: E402
from roboverse_learn.il.utils.normalizer import LinearNormalizer  # noqa: E402

ENDS = [40, 90, 150]


def make_data(path, fingers):
    """Three demonstrations with the given finger targets."""
    rng = np.random.default_rng(0)
    arm = np.cumsum(rng.normal(0, 0.01, (ENDS[-1], 9)), axis=0).astype(np.float32)
    root = zarr.group(str(path))
    root.create_group("data").create_dataset("state", data=arm)
    root["data"].create_dataset("action", data=np.concatenate([fingers, arm[:, 2:] + 0.01], axis=1).astype(np.float32))
    root.create_group("meta").create_dataset("episode_ends", data=np.array(ENDS))
    path.with_suffix(".json").write_text(json.dumps({"demos": [{"demo": i, "kept": i != 1} for i in range(4)]}))
    return path


def commands():
    x = np.full((ENDS[-1], 2), 0.04)
    for start in (0, 40, 90):
        x[start + 10 : start + 25] = 0.0
    return x


def positions():
    """The same grasps as finger positions: the hand stops at 0.0198 on the object, reached 5 steps after the command."""
    x = np.full((ENDS[-1], 2), 0.04)
    for start in (0, 40, 90):
        x[start + 10 : start + 25] = np.r_[np.linspace(0.036, 0.0198, 5), np.full(10, 0.0198)][:, None]
    return x


def command(data, method="h_a2a_v5", seed=0, *extra):
    args = type("Args", (), {"train_config": "default_train", "device": "cuda:0", "override": []})
    return run_task.train_command("stove_pan_firm", method, data, seed, 30, pathlib.Path("out"), args, extra)


def finished(path, data, cmd, method="h_a2a_v5", change=()):
    """A checkpoint as the training leaves it: its configuration, and the statistics of the targets and joints that it learned from."""
    from hydra import compose, initialize_config_dir
    from roboverse_learn.il.policies.h_a2a.gripper_commands import with_commands

    recipe.planned(cmd, method)  # registers the resolver
    with pytest.MonkeyPatch.context() as m, initialize_config_dir(str(recipe.ROOT / "roboverse_learn/il/configs"), version_base="1.3"):
        m.setenv("policy_name", method)
        cfg = compose("default_runner", overrides=[x for x in map(str, cmd) if "=" in x and not x.startswith(("--", "hydra."))])
        OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    root, normalizer = zarr.open(str(data), "r"), LinearNormalizer()
    action = root["data/action"][:]
    if cfg.dataset_config.finger_targets == "commands":
        action = with_commands(action, root["meta/episode_ends"][:])
    for part, k in change:
        cfg[part].pop(k)
    normalizer.fit({"action": action, "agent_pos": root["data/state"][:]})
    weights = {f"normalizer.{k}": v for k, v in normalizer.state_dict().items()}
    torch.save({"cfg": cfg, "state_dicts": {"ema_model": weights}}, open(path, "wb"), pickle_module=dill)
    return path


def test_the_same_training_has_no_differences(tmp_path):
    data = make_data(tmp_path / "a.zarr", commands())
    cmd = command(data)
    now = recipe.planned(cmd, "h_a2a_v5")
    assert now["train_config.training_params.num_epochs"] == 30 and now["train_config.dataloader.batch_size"] == 32 and now["policy_config.gripper_labels"] == "motion"
    ckpt = finished(tmp_path / "a.ckpt", data, cmd)
    assert recipe.differences(ckpt, now, data) == []
    elsewhere = make_data(tmp_path / "copy.zarr", commands())  # another folder on another GPU
    assert recipe.differences(ckpt, recipe.planned([*command(elsewhere), "train_config.training_params.device=cpu"], "h_a2a_v5"), elsewhere) == []


def test_other_settings_are_found(tmp_path):
    data = make_data(tmp_path / "a.zarr", commands())
    ckpt = finished(tmp_path / "a.ckpt", data, command(data))
    for cmd, method, word in (
        (command(data, seed=1), "h_a2a_v5", "training_params.seed was 0, now 1"),
        (command(data, "h_a2a_v5", 0, "train_config.optimizer.lr=0.0002"), "h_a2a_v5", "optimizer.lr was 0.0001, now 0.0002"),
        (command(data), "a2a", "policy_name was h_a2a_v5, now a2a"),
    ):
        assert any(word in x for x in recipe.differences(ckpt, recipe.planned(cmd, method), data)), word


def test_other_data_are_found(tmp_path):
    data = make_data(tmp_path / "a.zarr", commands())
    ckpt, now = finished(tmp_path / "a.ckpt", data, command(data)), recipe.planned(command(data), "h_a2a_v5")
    shifted = commands()
    shifted[60:70] = 0.0  # one more grasp of 10 steps
    assert "trained on other data: the mean of the targets differs" in " ".join(recipe.differences(ckpt, now, make_data(tmp_path / "b.zarr", shifted)))


def test_the_version_that_learns_commands_is_another_training(tmp_path):
    """On finger positions A2A's finger targets differ, so neither training may stand in for the other."""
    data = make_data(tmp_path / "lost.zarr", positions())
    as_is, new = command(data), command(data, run_task.COMMANDS)
    plan = {name: recipe.planned(cmd, run_task.config_of(name)) for name, cmd in (("h_a2a_v5", as_is), (run_task.COMMANDS, new))}
    assert run_task.config_of(run_task.COMMANDS) == "h_a2a_v5" and plan[run_task.COMMANDS]["dataset_config.finger_targets"] == "commands"
    a, b = finished(tmp_path / "a.ckpt", data, as_is), finished(tmp_path / "b.ckpt", data, new)
    assert recipe.differences(a, plan["h_a2a_v5"], data) == [] == recipe.differences(b, plan[run_task.COMMANDS], data)
    for ckpt, other, text in ((a, run_task.COMMANDS, "was recorded, now commands"), (b, "h_a2a_v5", "was commands, now recorded")):
        found = " ".join(recipe.differences(ckpt, plan[other], data))
        assert f"dataset_config.finger_targets {text}" in found and "the mean of the targets differs" in found


def test_trainings_from_before_the_finger_target_setting(tmp_path):
    """The main training started with code that did not know the setting. Its trainings learned the targets of the file."""
    for name, fingers in (("right", commands()), ("lost", positions())):
        data = make_data(tmp_path / f"{name}.zarr", fingers)
        ckpt = finished(tmp_path / f"{name}.ckpt", data, command(data), change=[("dataset_config", "finger_targets")])
        assert recipe.differences(ckpt, recipe.planned(command(data), "h_a2a_v5"), data) == []


def test_trainings_from_before_the_label_setting(tmp_path):
    """They used the 0.02 m rule: the same labels on commands, others on finger positions."""
    for name, fingers, same in (("right", commands(), True), ("lost", positions(), False)):
        data = make_data(tmp_path / f"{name}.zarr", fingers)
        ckpt = finished(tmp_path / f"{name}.ckpt", data, command(data), change=[("policy_config", "gripper_labels")])
        found = recipe.differences(ckpt, recipe.planned(command(data), "h_a2a_v5"), data)
        assert found == [] if same else len(found) == 1 and 'learned with the rule "threshold", now "motion"' in found[0], found


def test_the_check_runs_as_in_the_notebook(tmp_path):
    """Without PYTHONPATH and from another folder. The comparison of the labels needs the package of the repository."""
    data = make_data(tmp_path / "lost.zarr", positions())
    ckpt = finished(tmp_path / "lost.ckpt", data, command(data), change=[("policy_config", "gripper_labels")])
    (tmp_path / "plan.json").write_text(json.dumps(recipe.planned(command(data), "h_a2a_v5")))
    code = "import json, sys; sys.path.insert(0, sys.argv[1]); import recipe; print(recipe.differences(sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4]))"
    call = [sys.executable, "-c", code, str(recipe.ROOT / "scripts/h_a2a"), str(ckpt), str(tmp_path / "plan.json"), str(data)]
    done = subprocess.run(call, cwd=tmp_path, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, capture_output=True, text=True)
    assert done.returncode == 0 and 'learned with the rule "threshold", now "motion"' in done.stdout, done.stderr


def test_card(tmp_path):
    data = make_data(tmp_path / "a.zarr", commands())
    a, b = (recipe.card(d, {"x": 1}, "A100", source) for d, source in ((data, None), (make_data(tmp_path / "b.zarr", positions()), "old/runs")))
    assert a["demonstrations"] == [0, 2, 3] and a["episodes"] == 3 and a["frames"] == 150 and a["settings"] == {"x": 1} and a["gpu"] == "A100"
    assert a["data_sha256"] != b["data_sha256"] and (a["used_again_from"], b["used_again_from"]) == (None, "old/runs")
    json.dumps(a)
