"""Hand and object positions at the grasp, on synthetic rollouts."""

import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))

import reach_study as rs

T = 30


def rollout(start, hand, close=10):
    """An object at `start`, a hand that goes to `hand` and closes there; the target is a metre away."""
    cmd = np.full((T, 9), 0.04)
    cmd[close:, 0] = 0
    grip = np.linspace([0, 0, 0.5], [*hand, 0], T)
    grip[close:] = [*hand, 0]
    thing = np.tile([*start, 0.0], (T, 1))
    return dict(cmd=cmd, grip=grip, thing=thing, target=thing + [1.0, 0, 0])


def test_hand_position_in_the_ready_pose():
    # the known flange position in this pose is (0.3069, 0, 0.5903); the hand points straight down
    q = np.r_[0.04, 0.04, 0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4]
    assert rs.hand_position(q[None], (0, 0, 0))[0] == pytest.approx([0.3069, 0, 0.5903 - 0.0584], abs=1e-4)
    q[2] = np.pi / 2  # the first joint turns the arm about the vertical axis
    assert rs.hand_position(q[None], (1, 0, 0))[0] == pytest.approx([1, 0.3069, 0.5903 - 0.0584], abs=1e-4)


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_follow_is_the_share_of_the_shift(share):
    rng = np.random.default_rng(0)
    pairs = []
    for start in rng.uniform(-0.03, 0.03, (40, 2)):
        pairs.append(rs.grasp(**rollout(start, share * start + [0.02, 0.1])))
    start, hand = (np.array([p[k] for p in pairs]) for k in (0, 1))
    assert rs.follow(start, hand) == pytest.approx(share, abs=1e-9)


def test_grasp_counts_only_closing_at_the_object():
    log = rollout([0.0, 0.0], [0.01, 0.02])
    assert rs.grasp(**log)[1] == pytest.approx([1, 2])  # cm
    log["cmd"][:, 0] = 0.04
    assert rs.grasp(**log) is None  # the hand never closes
    log = rollout([0.0, 0.0], [0.99, 0.0])
    assert rs.grasp(**log) is None  # it closes at the target


def test_table_from_a_results_folder(tmp_path, capsys, monkeypatch):
    run = tmp_path / "eval" / "data" / "method" / "seed0" / "dev"
    (run / "episodes").mkdir(parents=True)
    rng = np.random.default_rng(1)
    rows = []
    for n, start in enumerate(rng.uniform(-0.03, 0.03, (20, 2))):
        far = n < 5  # five times the hand misses the usual place by 3 cm, and these rollouts fail
        log = rollout(start, start + [0.03 * far, 0.1], close=10 if n else T)  # rollout 0 never closes
        np.savez(run / "episodes" / f"{n:04d}.npz", cmd=log["cmd"], grip=log["grip"], bowl=log["thing"], plate=log["target"])
        rows.append({"episode": n, "success_release_aware": not far})
    (run / "episodes.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(sys, "argv", ["reach_study.py", "--store", str(tmp_path), "--split", "dev"])
    rs.main()
    cells = [c.strip() for c in capsys.readouterr().out.splitlines()[-1].strip("|").split("|")]
    assert cells[:4] == ["data", "method", "20", "1"]
    assert cells[6:] == ["1.00 (15)", "", "0.00 (4)"]
