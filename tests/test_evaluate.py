"""Simulator-free tests for scripts/h_a2a/evaluate.py (metrics, A2A-Th, release-aware success) and the diagnostic."""

import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))
import diagnose_heldout as D  # noqa: E402
import evaluate as E  # noqa: E402

JOINTS = ["panda_finger_joint1", "panda_finger_joint2"] + [f"panda_joint{i}" for i in range(1, 8)]
FC = [0, 1]


def make_log(b, bowl_z=None, checker=None, fingers_open=None):
    """b: commanded closed flags per step."""
    T = len(b)
    cmd = np.zeros((T, 9), np.float32)
    cmd[:, :2] = np.where(np.asarray(b)[:, None] == 1, 0.0, 0.04)
    bowl = np.zeros((T, 3), np.float32)
    bowl[:, 2] = -0.002 if bowl_z is None else bowl_z
    plate = np.tile(np.array([0.0, 0.0, 0.002], np.float32), (T, 1))
    chk = np.zeros(T, bool) if checker is None else np.asarray(checker, bool)
    fo = np.ones(T, bool) if fingers_open is None else np.asarray(fingers_open, bool)
    closed_once = np.maximum.accumulate(np.asarray(b) == 1)
    ra = chk & closed_once & fo
    return {"cmd": cmd, "qpos": cmd.copy(), "bowl": bowl, "plate": plate, "grip": bowl.copy(), "checker": chk,
            "release_aware": ra, "policy_ms": np.ones(T), "sim_ms": np.ones(T) * 2, "replan": np.arange(T) % 8 == 0}


def test_threshold_gripper_follows_first_finger():
    acts = [{"franka": {"dof_pos_target": {j: 0.3 for j in JOINTS}}}]
    acts[0]["franka"]["dof_pos_target"]["panda_finger_joint1"] = 0.019
    acts[0]["franka"]["dof_pos_target"]["panda_finger_joint2"] = 0.035
    out = E.threshold_gripper(acts, JOINTS)[0]["franka"]["dof_pos_target"]
    assert out["panda_finger_joint1"] == 0.0 and out["panda_finger_joint2"] == 0.0
    assert out["panda_joint3"] == 0.3
    acts[0]["franka"]["dof_pos_target"]["panda_finger_joint1"] = 0.021
    out = E.threshold_gripper(acts, JOINTS)[0]["franka"]["dof_pos_target"]
    assert out["panda_finger_joint1"] == 0.04 and out["panda_finger_joint2"] == 0.04


@pytest.mark.parametrize(
    "checker,closed,fingers,expect",
    [(True, True, [0.03, 0.03], True), (True, False, [0.04, 0.04], False), (True, True, [0.01, 0.03], False),
     (False, True, [0.04, 0.04], False), (True, True, [0.02, -0.02], True)],
)
def test_release_aware(checker, closed, fingers, expect):
    assert E.release_aware(checker, closed, fingers) is expect


def test_success_episode_metrics():
    b = [0] * 20 + [1] * 30 + [0] * 30
    z = np.r_[np.full(20, -0.002), np.full(30, 0.05), np.full(30, 0.01)]
    chk = np.r_[np.zeros(50, bool), np.ones(30, bool)]
    m = E.episode_metrics(make_log(b, z, chk), FC, settle_steps=10)
    assert m["success_release_aware"] and m["success_stable"] and m["failure"] is None
    assert m["first_close_step"] == 20 and m["first_release_step"] == 50 and m["first_success_step"] == 50
    assert m["n_close_cmd"] == 1 and m["n_gripper_switches"] == 2 and m["bowl_lifted"]


@pytest.mark.parametrize(
    "b,z,chk,fail",
    [([0] * 50, None, None, "no_close"),
     ([0] * 10 + [1] * 40, None, None, "grasp_miss"),
     ([0] * 10 + [1] * 40, np.r_[np.full(10, -0.002), np.full(40, 0.05)], None, "transport"),
     ([0] * 10 + [1] * 40, np.r_[np.full(10, -0.002), np.full(30, 0.05), np.full(10, 0.01)], np.r_[np.zeros(40, bool), np.ones(10, bool)], "release")],
)
def test_failure_taxonomy(b, z, chk, fail):
    log = make_log(b, z, chk, fingers_open=np.zeros(len(b), bool))  # gripper never ends open
    m = E.episode_metrics(log, FC, settle_steps=10)
    assert not m["success_release_aware"] and m["failure"] == fail


def test_checker_success_without_release_is_not_success():
    # bowl put on the plate but the gripper stays closed: released metric says success, release-aware does not
    b = [0] * 10 + [1] * 40
    z = np.r_[np.full(10, -0.002), np.full(30, 0.05), np.full(10, 0.01)]
    chk = np.r_[np.zeros(40, bool), np.ones(10, bool)]
    m = E.episode_metrics(make_log(b, z, chk, fingers_open=np.zeros(50, bool)), FC, settle_steps=10)
    assert m["success_checker_once"] and not m["success_release_aware"] and m["failure"] == "release"


def test_regrasp_counted_and_summary():
    b = [0] * 5 + [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5
    m1 = E.episode_metrics(make_log(b), FC, 10)
    assert m1["n_close_cmd"] == 2 and m1["n_open_cmd"] == 2
    m2 = E.episode_metrics(make_log([0] * 25), FC, 10)
    s = E.summarize([dict(m1, episode=0), dict(m2, episode=1)])
    assert s["episodes"] == 2 and s["episodes_with_regrasp"] == 1 and s["success_release_aware"] == 0.0
    assert s["failures"] == {"grasp_miss": 1, "no_close": 1}


def test_grip_point_prefers_finger_midpoint():
    fn, label = E.grip_point_fn(["base", "panda_hand", "panda_leftfinger", "panda_rightfinger"])
    bs = torch.zeros(1, 4, 13)
    bs[0, 2, :3] = torch.tensor([0.0, 0.0, 1.0])
    bs[0, 3, :3] = torch.tensor([0.0, 0.2, 1.0])
    assert np.allclose(fn(bs), [0.0, 0.1, 1.0]) and "finger" in label
    fn, label = E.grip_point_fn(["base", "hand"])
    assert "hand" in label


def test_k_from_chunk_matches_event_labels():
    from roboverse_learn.il.policies.h_a2a.labels import event_labels

    torch.manual_seed(0)
    T = 15
    for _ in range(50):
        acts = torch.zeros(4, T, 9)
        cut = torch.randint(0, T, (4,))
        for i in range(4):
            acts[i, :, 0] = torch.where(torch.arange(T) < cut[i], 0.04, 0.0)
        k_true, b_prev = event_labels(acts, n_obs_steps=8, chunk=8, finger_idx=0)
        b_chunk = (acts[:, 7:15, 0] < 0.02).long()
        assert torch.equal(D.k_from_chunk(b_chunk, b_prev.long()), k_true)


class FakeEnv:
    """Two objects; the bowl moves 1 cm up per step, the third step reaches the goal with open fingers."""

    def obs(self):
        pose = lambda *xyz: SimpleNamespace(root_state=torch.tensor([[*xyz, 1.0, 0, 0, 0, *[0.0] * 6]]))  # noqa: E731
        q = torch.zeros(1, 9)
        q[0, :2] = 0.04
        return SimpleNamespace(
            robots={E.ROBOT: SimpleNamespace(joint_pos=q, body_state=None)},
            objects={E.BOWL: pose(0, 0, 0.01 * self.t), E.PLATE: pose(0.5, 0, 0)},
            cameras={"camera0": SimpleNamespace(rgb=torch.zeros(1, 4, 4, 3, dtype=torch.uint8))},
        )

    def reset(self, states):
        self.t = 0
        return self.obs(), None

    def step(self, action):
        self.t += 1
        return self.obs(), None, [self.t >= 3], None, None


class FakeRunner:
    """Closes the fingers in the first step only."""

    def reset(self):
        self.action_cache, self.n = [], 0

    def get_action(self, obs):
        self.n += 1
        return [{E.ROBOT: {"dof_pos_target": {j: 0.0 if self.n == 1 else 0.04 for j in JOINTS}}}]


@pytest.mark.parametrize("names", [(), (E.BOWL, E.PLATE)])
def test_rollout_logs_the_poses_that_are_asked_for(names):
    args = SimpleNamespace(max_step=20, settle_steps=2, device="cpu", gripper_threshold=False, _grip_fn=lambda body: np.zeros(3))
    log, frames = E.run_episode(FakeEnv(), FakeRunner(), None, JOINTS, FC, args, False, poses=names)
    assert len(log["cmd"]) == 4 and log["release_aware"].tolist() == [False, False, True, True] and frames == []
    assert ("poses" in log) == bool(names)
    if names:
        assert log["poses"].shape == (4, 2, 7) and log["poses"].dtype == np.float32
        np.testing.assert_allclose(log["poses"][:, 0, 2], [0.01, 0.02, 0.03, 0.04])
        np.testing.assert_allclose(log["poses"][:, 0, :3], log["bowl"])
    assert E.episode_metrics(log, FC, 2)["success_release_aware"]


def test_the_motion_rule_closes_on_an_object_that_is_wider_than_the_threshold():
    """The policy predicts finger positions that stop at 26 mm: a hand that follows them presses weakly, and the 0.02 m rule never closes."""
    opening = [40, 40, 39, 36, 30, *[26] * 8, 27, 31, 38, 40, 40]

    class Positions(FakeRunner):
        def get_action(self, obs):
            self.n += 1
            return [{E.ROBOT: {"dof_pos_target": {j: opening[self.n - 1] / 1000 for j in JOINTS}}}]

    def fingers(**rule):
        args = SimpleNamespace(**{"max_step": len(opening), "settle_steps": 99, "device": "cpu", "gripper_threshold": False, "gripper_motion": False, "_grip_fn": lambda body: np.zeros(3), **rule})
        return E.run_episode(FakeEnv(), Positions(), None, JOINTS, FC, args, False)[0]["cmd"][:, FC]

    np.testing.assert_allclose(fingers(), np.repeat(np.array(opening)[:, None] / 1000, 2, 1), atol=1e-7)
    np.testing.assert_allclose(fingers(gripper_threshold=True), 0.04)
    np.testing.assert_allclose(fingers(gripper_motion=True)[:, 0], [0.04] * 3 + [0.0] * 11 + [0.04] * 4)
