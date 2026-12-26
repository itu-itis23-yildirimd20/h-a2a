"""The training queue: every version of the data has its own checkpoints, and the shared-demonstrations subset is right."""

import json
import pathlib
import sys

import numpy as np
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


def test_every_data_version_trains_its_own_checkpoint(tmp_path, monkeypatch):
    """One session runs several versions in a row; none may pick up the checkpoint or the episodes of another."""
    trained, evaluated = [], []

    def fake_sh(cmd, log=None, env=None):
        out = pathlib.Path(next(x for x in cmd if str(x).startswith("hydra.run.dir=")).split("=", 1)[1])
        trained.append(next(str(x) for x in cmd if "zarr_path=" in str(x)))
        (out / "checkpoints").mkdir(parents=True)
        epochs = next(x for x in cmd if "num_epochs=" in str(x)).split("=")[1]
        trained[-1] += f" {epochs} epochs"
        (out / "checkpoints" / f"{epochs}.ckpt").write_text(trained[-1])
        log.write_text("log")

    monkeypatch.setattr(run_task, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(run_task, "sh", fake_sh)
    monkeypatch.setattr(run_task, "slim_checkpoint", lambda src, dst: dst.write_text(src.read_text()))
    monkeypatch.setattr(run_task, "get_data", lambda task, gripper, store, jobs: tmp_path / f"{task}_{gripper}.zarr")
    monkeypatch.setattr(run_task, "common_subset", lambda src, other, dst: dst)
    monkeypatch.setattr(run_task, "evaluate", lambda task, method, seed, ckpt, th, store, args: evaluated.append((args.data, th, ckpt.read_text())))
    versions = [["motion"], ["recorded"], ["motion", "--common", "recorded"], ["recorded", "--common", "motion"], ["motion", "--epochs", "90"]]
    for v in versions * 2:  # the second round finds everything finished
        monkeypatch.setattr(sys, "argv", ["run_task.py", "--task", "bowl", "--methods", "a2a", "--seeds", "0", "--store", str(tmp_path / "store"), "--gripper", *v])
        run_task.main()
    assert len(trained) == len(set(trained)) == 5
    assert len({name for name, _, _ in evaluated}) == 5
    assert len({(name, ckpt) for name, _, ckpt in evaluated}) == 5  # each version always sees its own checkpoint
    assert {p.name for p in (tmp_path / "store" / "runs").iterdir()} == {"bowl", "bowl_recorded", "bowl_motion_common", "bowl_recorded_common", "bowl_90ep"}
