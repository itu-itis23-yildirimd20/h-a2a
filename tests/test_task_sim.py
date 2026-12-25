"""Pure helpers of the multi-task scripts (no simulator)."""

import copy
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))

from state_study import H, NOBS, T, window_rows  # noqa: E402
from task_sim import ARM, JOINTS, SPECS, action_dict, action_matrix, sample_states  # noqa: E402

from roboverse_learn.il.policies.h_a2a.labels import window_positions  # noqa: E402


def test_state_study_windows_equal_those_of_the_image_dataset():
    pytest.importorskip("numba")
    from roboverse_learn.il.utils.sampler import create_indices

    ends = np.array([37, 90, 131])
    idx = create_indices(ends, sequence_length=T, pad_before=NOBS - 1, pad_after=H - 1, episode_mask=np.ones(3, bool))
    np.testing.assert_array_equal(window_rows(ends), window_positions(idx, T))


def test_action_matrix_and_dict_are_inverse_and_follow_the_joint_order():
    row = np.arange(9) / 10
    d = action_dict(row)[0]["franka"]["dof_pos_target"]
    assert list(d) == list(JOINTS) == sorted(d)
    np.testing.assert_allclose(action_matrix([{"dof_pos_target": d}])[0], row)
    np.testing.assert_allclose(action_matrix(action_dict(row))[0], row)


def fake_file(n=20):
    rng = np.random.default_rng(0)
    eps = []
    for _ in range(n):
        joints = {j: np.array([rng.normal(0.5, 0.02)], np.float32) for j in ARM}
        eps.append({"init_state": {"franka": {"dof_pos": joints}, "pan": {"pos": [0.0, 0.0, 0.3]}, "stove": {"pos": [1.0, 1.0, 0.1]}}})
    return {"franka": eps}


def test_sampled_states_stay_in_their_boxes_and_depend_only_on_the_seed():
    data, boxes = fake_file(), {"pan": (-0.05, 0.05, 0.1, 0.2)}
    before = copy.deepcopy(data)
    a, b, c = (sample_states(data, boxes, 50, s) for s in (1, 1, 2))
    pa = np.array([s["pan"]["pos"] for s in a])
    np.testing.assert_array_equal(pa, [s["pan"]["pos"] for s in b])
    assert not np.allclose(pa, [s["pan"]["pos"] for s in c])
    assert (np.abs(pa[:, 0]) <= 0.05).all() and (pa[:, 1] >= 0.1).all() and (pa[:, 1] <= 0.2).all() and (pa[:, 2] == 0.3).all()
    assert all(s["stove"]["pos"] == [1.0, 1.0, 0.1] for s in a)
    assert data["franka"][0]["init_state"]["pan"] == before["franka"][0]["init_state"]["pan"]


def test_every_task_has_separate_training_dev_and_test_states():
    for s in SPECS.values():
        if s.boxes is None:
            spans = [s.demos, s.dev_demos, s.test_demos]
            used = [i for lo, hi in spans for i in range(lo, hi)]
            assert len(used) == len(set(used))
