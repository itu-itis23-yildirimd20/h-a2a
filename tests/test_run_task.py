"""The training queue: every version of the data has its own checkpoints, and the shared-demonstrations subset is right."""

import json
import pathlib
import sys

import numpy as np
import pytest
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/h_a2a"))
import run_task  # noqa: E402


def make_data(path, kept, lengths):
    """Demonstration i fills its rows with the value i."""
    demos = [{"demo": i, "steps": n, "success_any": True, "kept": i in kept} for i, n in enumerate(lengths)]
    values = np.concatenate([np.full(n, i) for i, n in enumerate(lengths) if i in kept])
    root = zarr.group(str(path))
    data = root.create_group("data")
    data.create_dataset("state", data=np.repeat(values[:, None], 9, 1).astype(np.float32))
    data.create_dataset("head_camera", data=np.broadcast_to(values[:, None, None, None], (len(values), 3, 4, 4)).astype(np.uint8))
    root.create_group("meta").create_dataset("episode_ends", data=np.cumsum([n for i, n in enumerate(lengths) if i in kept]))
    path.with_suffix(".json").write_text(json.dumps({"kept": len(kept), "frames": len(values), "demos": demos}))
    return path


def test_common_subset_keeps_the_demonstrations_of_both_versions(tmp_path):
    a = make_data(tmp_path / "a.zarr", {0, 2, 3}, [4, 5, 6, 7])
    b = make_data(tmp_path / "b.zarr", {0, 1, 3}, [4, 5, 6, 7])
    out = zarr.open(str(run_task.common_subset(a, b, tmp_path / "c.zarr")), "r")
    assert out["meta/episode_ends"][:].tolist() == [4, 11]
    assert out["data/state"][:, 0].tolist() == [0] * 4 + [3] * 7
    assert out["data/head_camera"][:, 0, 0, 0].tolist() == [0] * 4 + [3] * 7
    assert out["data/state"].dtype == np.float32 and out["data/head_camera"].dtype == np.uint8
    info = json.loads((tmp_path / "c.json").read_text())
    assert info["kept"] == 2 and [r["demo"] for r in info["demos"] if r["kept"]] == [0, 3]


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """run_task.main with training and evaluation replaced by notes of what was asked for."""
    trained, evaluated = [], []

    def fake_sh(cmd, log=None, env=None):
        out = pathlib.Path(next(x for x in cmd if str(x).startswith("hydra.run.dir=")).split("=", 1)[1])
        option = {k: next(x for x in cmd if f"{k}=" in str(x)).split("=")[1] for k in ("zarr_path", "num_epochs", "seed")}
        trained.append((pathlib.Path(option["zarr_path"]).stem, option["num_epochs"], env["policy_name"], option["seed"]))
        (out / "checkpoints").mkdir(parents=True)
        (out / "checkpoints" / f"{option['num_epochs']}.ckpt").write_text(str(trained[-1]))
        log.write_text("log")

    monkeypatch.setattr(run_task, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(run_task, "sh", fake_sh)
    monkeypatch.setattr(run_task, "slim_checkpoint", lambda src, dst: dst.write_text(src.read_text()))
    monkeypatch.setattr(run_task, "get_data", lambda task, gripper, store, jobs: tmp_path / f"{task}_{gripper}.zarr")
    monkeypatch.setattr(run_task, "common_subset", lambda src, other, dst: dst)
    monkeypatch.setattr(run_task, "evaluate", lambda task, method, seed, ckpt, th, store, args: evaluated.append((args.data, th, ckpt.read_text())))

    def go(*argv):
        monkeypatch.setattr(sys, "argv", ["run_task.py", "--store", str(tmp_path / "store"), *argv])
        run_task.main()

    return go, trained, evaluated, tmp_path / "store"


def test_every_data_version_trains_its_own_checkpoint(queue):
    """One session runs several versions in a row; none may pick up the checkpoint or the episodes of another."""
    go, trained, evaluated, store = queue
    versions = [["motion"], ["recorded"], ["motion", "--common", "recorded"], ["recorded", "--common", "motion"], ["motion", "--epochs", "90"]]
    for v in versions * 2:  # the second round finds everything finished
        go("--task", "bowl", "--methods", "a2a", "--seeds", "0", "--gripper", *v)
    assert len(trained) == len(set(trained)) == 5
    assert len({name for name, _, _ in evaluated}) == 5
    assert len({(name, ckpt) for name, _, ckpt in evaluated}) == 5  # each version always sees its own checkpoint
    assert {p.name for p in (store / "runs").iterdir()} == {"bowl", "bowl_recorded", "bowl_motion_common", "bowl_recorded_common", "bowl_90ep"}


def test_plans_run_every_part_seed_by_seed(queue):
    go, trained, evaluated, store = queue
    go("--plan", "bowl", "--seeds", "0", "1")
    assert [(m, s) for _, _, m, s in trained] == [(m, s) for s in "01" for _ in range(2) for m in ("a2a", "h_a2a_v2b")]
    assert [d for d, _, _, _ in trained[:4]] == ["h_a2a_bowl_recorded_common_motion"] * 2 + ["h_a2a_bowl_motion_common_recorded"] * 2
    assert {e for _, e, _, _ in trained} == {"30"} and len(evaluated) == 2 * 2 * 3
    go("--plan", "stove_pan", "--seeds", "0")
    assert trained[8:] == [("stove_pan_motion", "30", "a2a", "0"), ("stove_pan_motion", "30", "h_a2a_v2b", "0")]
    go("--plan", "stack_cube", "--seeds", "0", "--methods", "a2a")
    assert trained[10:] == [("stack_cube_300_motion", "90", "a2a", "0")]
    assert {p.name for p in (store / "runs").iterdir()} == {"bowl_recorded_common", "bowl_motion_common", "stove_pan", "stack_cube_300_90ep"}
