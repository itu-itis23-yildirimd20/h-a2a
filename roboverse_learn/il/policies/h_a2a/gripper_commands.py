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

Files that already store commands (ManiSkill Stack Cube: 0.0 / 0.04) are left unchanged by both rules.
"""

from __future__ import annotations

import numpy as np

from .labels import CLOSED_VALUE, OPEN_VALUE, THRESHOLD

MODES = ("recorded", "threshold", "motion")
DELTA = 0.003  # 3 mm per finger: above the jitter of a held object, below any deliberate motion


def commands_from_motion(opening: np.ndarray, delta: float = DELTA, release_margin: float = 0.001) -> np.ndarray:
    """
    Args:
        opening: (T,) finger opening per finger in metres (mean of the absolute targets of both fingers)
        delta: opening change that counts as a deliberate motion
        release_margin: extra opening needed for a release, so that a settling grasp is not read as one
    Returns:
        (T,) int array, 1 = close command. The gripper is assumed to start open.
    """
    w = np.asarray(opening, dtype=np.float64)
    assert w.ndim == 1
    b = np.zeros(len(w), dtype=np.int64)
    closed, ref = 0, (w[0] if len(w) else 0.0)
    for t in range(len(w)):
        if closed:
            ref = min(ref, w[t])
            if w[t] - ref > delta + release_margin:
                closed, ref = 0, w[t]
        else:
            ref = max(ref, w[t])
            if ref - w[t] > delta:
                closed, ref = 1, w[t]
        b[t] = closed
    return b


def recover_commands(fingers: np.ndarray, mode: str, delta: float = DELTA) -> np.ndarray:
    """(T, 2) recorded finger targets -> (T,) binary commands. mode = "threshold" or "motion"."""
    f = np.abs(np.asarray(fingers, dtype=np.float64))
    assert f.ndim == 2 and f.shape[1] == 2, f.shape
    if mode == "threshold":
        return (f[:, 0] < THRESHOLD).astype(np.int64)
    if mode == "motion":
        return commands_from_motion(f.mean(axis=1), delta=delta)
    raise ValueError(f"mode must be one of {MODES[1:]}, got {mode}")


def command_targets(fingers: np.ndarray, mode: str, delta: float = DELTA) -> np.ndarray:
    """(T, 2) recorded finger targets -> (T, 2) targets to execute and to train on."""
    f = np.asarray(fingers, dtype=np.float64)
    if mode == "recorded":
        return f.copy()
    b = recover_commands(f, mode, delta=delta)
    v = np.where(b == 1, CLOSED_VALUE, OPEN_VALUE)
    return np.stack([v, v], axis=1)
