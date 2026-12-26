"""The hand alone and the arm alone: which part of the action comes from the policy, and when the right fingers switch (no simulator)."""

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))

from hand_or_arm import ArmAlone, HandAlone, RightFingers, known_solution  # noqa: E402


class Policy:
    """Closes from its second chunk on and moves the arm somewhere else."""

    calls = 0

    def predict_action(self, obs):
        self.calls += 1
        action = torch.full((1, 8, 9), 5.0)
        action[..., :2] = 0.04 if self.calls == 1 else 0.012
        return {"action": action}


class Kinematics:
    """The first three joints are the position of the hand."""

    def pose(self, q):
        return np.asarray(q[:3], float), None


def run(actor, n):
    actor.reset()
    return np.stack([actor(np.zeros(9, np.float32), np.zeros(3, np.float32), t) for t in range(n)])


def test_hand_alone_takes_the_arm_from_the_path_and_the_fingers_from_the_policy():
    path = np.arange(12)[:, None] * np.ones(9)
    for fingers, closed in ((None, 0.012), ("th", 0.0), ("motion", 0.0)):
        actor = HandAlone(Policy(), fingers)
        actor.path = path
        out = run(actor, 16)
        np.testing.assert_array_equal(out[:, 2:], path[np.minimum(np.arange(16), 11), 2:])  # the last target is held
        np.testing.assert_allclose(out[:, 0], [0.04] * 8 + [closed] * 8, atol=1e-7)


def test_arm_alone_takes_the_fingers_from_the_rule():
    actor = ArmAlone(Policy())
    targets = iter([0.04, 0.0] * 5)
    actor.right = lambda q, position: next(targets)
    out = run(actor, 10)
    np.testing.assert_array_equal(out[:, :2], np.repeat([[0.04, 0.04], [0.0, 0.0]] * 5, 1, 0))
    assert (out[:, 2:] == 5).all()


def drive(fingers, hand, thing):
    """Targets of the fingers while the hand and the object move along the given x positions."""
    q = np.zeros((len(hand), 9))
    q[:, 2] = hand
    return np.array([fingers(a, np.array([x, 0, 0])) for a, x in zip(q, thing)])


def test_right_fingers_close_at_the_object_and_open_at_the_target():
    known = {"path": None, "reach": 0.1, "place": np.array([1.0, 0, 0])}
    come, stay, carry, rest = np.linspace(-0.5, -0.1, 21)[:-1], np.full(20, -0.1), np.linspace(-0.1, 0.9, 41)[1:], np.full(20, 0.9)
    hand = np.r_[come, stay, carry, rest]
    out = drive(RightFingers(Kinematics(), known), hand, np.r_[np.zeros(40), carry + 0.1, np.full(20, 1.0)])
    switches = np.flatnonzero(np.diff(out)) + 1
    assert out[0] == 0.04 and out[-1] == 0.04 and len(switches) == 2
    assert 20 <= switches[0] <= 24 and 80 <= switches[1] <= 84  # within a few steps of the standstill


def test_right_fingers_wait_until_the_hand_is_near():
    known = {"path": None, "reach": 0.1, "place": None}
    assert (drive(RightFingers(Kinematics(), known), np.full(30, -0.2), np.zeros(30)) == 0.04).all()  # stops 7 cm too early
    out = drive(RightFingers(Kinematics(), known), np.full(30, -0.12), np.zeros(30))
    assert out[2] == 0.04 and (out[3:] == 0.0).all()  # no place: the object is not let go


def test_known_solution_reads_the_last_grasp_and_the_last_release():
    closed = np.zeros(120, bool)
    closed[20:40] = closed[60:100] = True  # a first grasp that failed
    closed[105:110] = True  # the opening at 100 is taken back at once, the one at 110 lasts
    path = np.zeros((120, 9))
    path[:, 0] = np.where(closed, 0.0, 0.04)
    q, obj = np.zeros((120, 9)), np.zeros((120, 14))
    q[:, 2], obj[:, 0] = np.arange(120) / 100, 2.0
    obj[60:, 0] = 2.0 + np.arange(60) / 100
    known = known_solution(Kinematics(), path, {"q": q, "obj": obj})
    assert known["path"] is path and np.isclose(known["reach"], 1.4)  # hand at 0.6, object at 2.0
    np.testing.assert_allclose(known["place"], [2.5, 0, 0])
    path[20:, 0] = 0.0
    assert known_solution(Kinematics(), path, {"q": q, "obj": obj})["place"] is None  # never let go
