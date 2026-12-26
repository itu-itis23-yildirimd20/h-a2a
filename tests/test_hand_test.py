"""The hand-alone test: the arm follows the given path, the fingers follow the policy (no simulator)."""

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))

from hand_test import OnPath  # noqa: E402


class Policy:
    """Closes from its second chunk on and moves the arm somewhere else."""

    calls = 0

    def predict_action(self, obs):
        self.calls += 1
        action = torch.full((1, 8, 9), 5.0)
        action[..., :2] = 0.04 if self.calls == 1 else 0.012
        return {"action": action}


def test_arm_from_the_path_and_fingers_from_the_policy():
    path = np.arange(12)[:, None] * np.ones(9)
    for fingers, closed in ((None, 0.012), ("th", 0.0), ("motion", 0.0)):
        actor = OnPath(Policy(), fingers)
        actor.reset()
        actor.path = path
        out = np.stack([actor(np.zeros(9, np.float32), np.zeros(3, np.float32), t) for t in range(16)])
        np.testing.assert_array_equal(out[:, 2:], path[np.minimum(np.arange(16), 11), 2:])  # the last target is held
        np.testing.assert_allclose(out[:, 0], [0.04] * 8 + [closed] * 8, atol=1e-7)
