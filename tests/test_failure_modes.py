"""Names of the failures, on synthetic rollouts: object 0 has to go to object 1, object 2 stands in the way."""

import json
import pathlib
import sys
import tarfile

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))

import failure_modes as fm

T = 40


def turned(degrees):
    """Quaternion (w, x, y, z) of a rotation about the x axis."""
    a = np.radians(degrees) / 2
    return [np.cos(a), np.sin(a), 0, 0]


def rollout(close=10, lift=0.2, tip=None, neighbour=None, on_target=False, knob=None):
    """The hand stands at the object and closes at `close`. tip, neighbour: steps at which object 0 / 2 falls over."""
    poses = np.zeros((T, 3, 7))
    poses[:, :, :3] = [[0, 0, 0], [1, 0, 0], [0.5, 0, 0]]
    poses[:, :, 3] = 1
    poses[close:, 0, 2] = lift
    for k, step in ((0, tip), (2, neighbour)):
        if step is not None:
            poses[step:, k, 3:] = turned(40)
    cmd, grip = np.full((T, 9), 0.04), np.zeros((T, 3)) + [0.05, 0, 0]
    cmd[close:, 0] = 0
    if knob is not None:  # an earlier grasp at the target
        cmd[knob : knob + 2, 0] = 0
        grip[: knob + 2] = [0.95, 0, 0]
    return {"poses": poses, "cmd": cmd, "grip": grip, "checker": np.full(T, on_target)}


@pytest.mark.parametrize(
    "case, name",
    [
        (dict(tip=5), "tipped"),
        (dict(lift=0.02), "not lifted"),
        (dict(neighbour=20), "knocked over"),
        (dict(on_target=True), "not released"),
        (dict(), "misplaced"),
        (dict(tip=20), "misplaced"),  # tilted in the hand: not the reason named "tipped"
        (dict(tip=5, neighbour=20, lift=0.0), "tipped"),  # the first that fits
    ],
)
def test_names(case, name):
    assert fm.failure_mode(rollout(**case)) == name


def test_a_close_command_at_the_target_does_not_count():
    log = rollout(knob=3, tip=6)
    assert fm.grasp_step(log, 0, 1) == 10
    assert fm.failure_mode(log) == "tipped"  # after the knob, before the hand closes on the object


def test_an_object_that_starts_turned_is_not_tilted():
    log = rollout()
    log["poses"][:, 0, 3:] = turned(90)
    assert fm.tilt(log["poses"][:, 0, 3:]).max() < 1e-3
    assert fm.failure_mode(log) == "misplaced"


@pytest.mark.parametrize("archive", [False, True])
def test_count_reads_folder_and_archive(tmp_path, archive):
    logs = {0: rollout(tip=5), 1: rollout(), 2: rollout(neighbour=20)}
    folder = tmp_path / "episodes"
    folder.mkdir()
    for k, log in logs.items():
        np.savez_compressed(folder / f"{k:04d}.npz", **log)
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps({"episode": k, "success_release_aware": k == 1}) + "\n" for k in logs))
    if archive:
        with tarfile.open(tmp_path / "episodes.tar", "w") as tar:
            tar.add(folder, arcname="episodes")
        for f in folder.iterdir():
            f.unlink()
        folder.rmdir()
    out = fm.count(tmp_path)
    assert (out["rollouts"], out["failures"], out["tipped"], out["knocked over"], out["misplaced"]) == (3, 2, 1, 1, 0)


def test_hand_success_leaves_out_what_the_arm_tipped():
    sums = {"rollouts": 10, "failures": 5, "tipped": 3}
    assert fm.hand_success(sums) == pytest.approx(5 / 7)
    assert np.isnan(fm.hand_success({"rollouts": 2, "failures": 2, "tipped": 2}))
