import numpy as np
import pytest

from roboverse_learn.il.policies.h_a2a.gripper_commands import command_targets, commands_from_motion, recover_commands


def demo(width, jitter=0.0, seed=0):
    """open 20 steps, close to `width` in 4 steps, hold 30, open in 4 steps, stay open 10."""
    w = np.r_[np.full(20, 0.04), np.linspace(0.04, width, 5)[1:], np.full(30, width), np.linspace(width, 0.04, 5)[1:], np.full(10, 0.04)]
    return w + np.random.default_rng(seed).uniform(-jitter, jitter, len(w))


@pytest.mark.parametrize("width", [0.002, 0.012, 0.02, 0.026, 0.031])
def test_motion_finds_one_close_and_one_release_for_any_object_width(width):
    b = commands_from_motion(demo(width, jitter=0.0005))
    d = np.diff(b)
    assert (d == 1).sum() == 1 and (d == -1).sum() == 1
    assert abs(int(np.flatnonzero(d == 1)[0]) + 1 - 20) <= 2
    assert abs(int(np.flatnonzero(d == -1)[0]) + 1 - 54) <= 2


def test_threshold_misses_wide_objects_and_motion_does_not():
    f = np.stack([demo(0.026)] * 2, axis=1)
    assert recover_commands(f, "threshold").max() == 0
    assert recover_commands(f, "motion").max() == 1


def test_both_rules_keep_a_file_that_already_stores_commands():
    b = np.r_[np.zeros(15, int), np.ones(20, int), np.zeros(5, int)]
    f = np.where(b == 1, 0.0, 0.04)
    f = np.stack([f, f], axis=1)
    for mode in ("threshold", "motion"):
        np.testing.assert_array_equal(recover_commands(f, mode), b)
        np.testing.assert_allclose(command_targets(f, mode), f)


def test_recorded_is_a_copy_and_mirrored_finger_sign_is_accepted():
    f = np.stack([demo(0.01), -demo(0.01)], axis=1)
    out = command_targets(f, "recorded")
    np.testing.assert_allclose(out, f)
    assert out is not f
    np.testing.assert_array_equal(recover_commands(f, "motion"), recover_commands(np.abs(f), "motion"))


def test_an_open_gripper_that_only_jitters_never_closes():
    assert commands_from_motion(0.039 + np.random.default_rng(1).uniform(-0.001, 0.001, 200)).max() == 0
