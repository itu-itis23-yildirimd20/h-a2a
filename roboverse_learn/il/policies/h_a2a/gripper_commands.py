"""
Recover binary gripper commands from demonstrations that recorded finger POSITIONS.

Why this exists. In the RoboVerse files converted from LIBERO, the finger "target" of step t is the finger position
measured at step t + 1 (the difference is 0.0 mm while an object is held): the open / close command that the operator
gave is lost. A finger position controller presses in proportion to the distance between target and contact, so these
targets grip more weakly than a close command (Pick-Place Bowl: median 0.56 N instead of 0.81 N) and grasps slip more
often. Replaying the 50 Pick-Place Bowl demonstrations in MuJoCo reaches the goal 41/50 times with the recorded targets
and 50/50 times with the commands recovered here (scripts/h_a2a/replay_gripper.py).

Two ways to recover the command b_t (1 = close):

    threshold   b_t = 1 iff the first finger target < 0.02. This is the rule of the proposal and of A2A-Th. It needs an
                object thinner than about 4 cm: on wider objects the fingers stop above 0.02 and the rule never closes.
    motion      b_t switches when the fingers start to move: to 1 when the opening has shrunk by `delta` from its largest
                value since the last release, to 0 when it has grown by `delta` from its smallest value since the last
                close. It does not depend on the width of the object.

Both rules replace a partial close by a full one or by none. LIBERO's Open Drawer (fingers stay above 0.02 in 41 of 50
demonstrations) opens 46/50 times as recorded and only 30/50 times with "motion".

Files that already store commands (ManiSkill Stack Cube: 0.0 / 0.04) are left unchanged by both rules. They also give a check
with a known answer: positions_as_targets() removes the command in the same way as the LIBERO files, and the recovered command can
be compared with the true one (scripts/h_a2a/replay_gripper.py --remove_command). The cube is as wide as the threshold, so the
threshold rule fails there. The motion rule finds every command, but needs settle > 0: the closing fingers run 5 mm into the soft
contact and spring back, which is not a release.
"""

from __future__ import annotations

import numpy as np

from .labels import CLOSED_VALUE, OPEN_VALUE, THRESHOLD

MODES = ("recorded", "threshold", "motion")
DELTA = 0.003  # 3 mm per finger: above the jitter of a held object, below any deliberate motion
MARGIN = 0.001  # extra opening needed for a release, so that a settling grasp is not read as one
SETTLE = 6  # steps in which a grasp may spring back, for the labels of H-A2A v5 and for A2A-M: right on Stack Cube, no change on Bowl, 16 of 12,091 steps on Stove + Pan


class MotionRule:
    """
    The motion rule, one step at a time: finger opening in metres -> 1 = closed. For recorded fingers (commands_from_motion) and for finger
    targets that a policy predicts while it runs (A2A-M, the counterpart of A2A-Th for objects of any width).
    """

    def __init__(self, delta: float = DELTA, release_margin: float = MARGIN, settle: int = SETTLE):
        self.delta, self.release, self.settle = delta, delta + release_margin, settle
        self.reset()

    def reset(self):
        self.closed, self.since, self.t, self.ref = 0, 0, 0, None

    def __call__(self, opening: float) -> int:
        w = float(opening)
        self.ref = w if self.ref is None else self.ref
        if self.closed:
            self.ref = w if self.t - self.since <= self.settle else min(self.ref, w)
            if w - self.ref > self.release:
                self.closed, self.ref = 0, w
        else:
            self.ref = max(self.ref, w)
            if self.ref - w > self.delta:
                self.closed, self.since, self.ref = 1, self.t, w
        self.t += 1
        return self.closed


def commands_from_motion(opening: np.ndarray, delta: float = DELTA, release_margin: float = MARGIN, settle: int = 0) -> np.ndarray:
    """
    Args:
        opening: (T,) finger opening per finger in metres (mean of the absolute targets of both fingers)
        delta: opening change that counts as a deliberate motion
        release_margin: extra opening needed for a release, so that a settling grasp is not read as one
        settle: steps after a close in which the smallest opening is not kept yet, for grasps that spring back
    Returns:
        (T,) int array, 1 = close command. The gripper is assumed to start open.
    """
    w = np.asarray(opening, dtype=np.float64)
    assert w.ndim == 1
    rule = MotionRule(delta, release_margin, settle)
    return np.array([rule(x) for x in w], dtype=np.int64)


def recover_commands(fingers: np.ndarray, mode: str, delta: float = DELTA, settle: int = 0) -> np.ndarray:
    """(T, 2) recorded finger targets -> (T,) binary commands. mode = "threshold" or "motion"."""
    f = np.abs(np.asarray(fingers, dtype=np.float64))
    assert f.ndim == 2 and f.shape[1] == 2, f.shape
    if mode == "threshold":
        return (f[:, 0] < THRESHOLD).astype(np.int64)
    if mode == "motion":
        return commands_from_motion(f.mean(axis=1), delta=delta, settle=settle)
    raise ValueError(f"mode must be one of {MODES[1:]}, got {mode}")


def episode_commands(fingers: np.ndarray, ends: np.ndarray, settle: int = SETTLE) -> np.ndarray:
    """
    Open / closed at every step of a data set: (N, 2) finger targets of all episodes, which stop at `ends` -> (N,) int64. Targets that are
    commands already are returned as they are. Finger positions as in the LIBERO files are read by the motion rule, on objects of any width.
    """
    f = np.abs(np.asarray(fingers, dtype=np.float64))
    if (np.isclose(f, CLOSED_VALUE, atol=1e-6) | np.isclose(f, OPEN_VALUE, atol=1e-6)).all():
        return (f[:, 0] < THRESHOLD).astype(np.int64)  # the motion rule would miss a release within `settle` steps of a close
    starts = np.r_[0, np.asarray(ends)[:-1]]
    return np.concatenate([recover_commands(fingers[s:e], "motion", settle=settle) for s, e in zip(starts, ends)])


def command_targets(fingers: np.ndarray, mode: str, delta: float = DELTA, settle: int = 0) -> np.ndarray:
    """(T, 2) recorded finger targets -> (T, 2) targets to execute and to train on."""
    f = np.asarray(fingers, dtype=np.float64)
    if mode == "recorded":
        return f.copy()
    b = recover_commands(f, mode, delta=delta, settle=settle)
    v = np.where(b == 1, CLOSED_VALUE, OPEN_VALUE)
    return np.stack([v, v], axis=1)


def positions_as_targets(after_step: np.ndarray) -> np.ndarray:
    """
    (T, 2) finger positions measured after each step -> targets that no longer hold the command, as in RoboVerse's LIBERO files:
    the target of step t is the position measured at step t + 1. Clipped to the range that the gripper accepts.
    """
    return np.clip(np.abs(np.asarray(after_step, dtype=np.float64)), CLOSED_VALUE, OPEN_VALUE)
