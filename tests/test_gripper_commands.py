import numpy as np
import pytest

from roboverse_learn.il.policies.h_a2a.gripper_commands import SETTLE, MotionRule, command_targets, commands_from_motion, episode_commands, positions_as_targets, recover_commands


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


def test_a_grasp_that_springs_back_is_no_release_after_the_settling_time():
    """Finger positions measured on Stack Cube (mm per finger): the fingers run into the cube and come back to its surface."""
    mm = [40, 40, 40, 33.8, 22.2, 15.0, 14.8, 16.2, 17.6, 18.5, 19.1, 19.5, *[19.7] * 40, 21, 27, 33, 39, 41]
    f = positions_as_targets(np.repeat(np.array(mm)[:, None] / 1000, 2, 1))
    assert f.max() == 0.04
    np.testing.assert_array_equal(np.flatnonzero(np.diff(recover_commands(f, "motion"))) + 1, [3, 10])  # reads a release while the cube is held
    b = recover_commands(f, "motion", settle=6)
    np.testing.assert_array_equal(np.flatnonzero(np.diff(b)) + 1, [3, 53])
    np.testing.assert_array_equal(command_targets(f, "motion", settle=6)[:, 0] == 0.0, b == 1)


def test_the_rule_gives_the_same_answer_while_a_policy_runs():
    """MotionRule sees one opening at a time and starts anew with every episode."""
    rule = MotionRule()
    for width, seed in ((0.012, 0), (0.02, 1), (0.031, 2)):
        w = demo(width, jitter=0.0005, seed=seed)
        rule.reset()
        assert [rule(x) for x in w] == commands_from_motion(w, settle=SETTLE).tolist()


def test_episodes_are_read_one_by_one():
    """The first one ends with a closed hand, the second one starts open: no release between them."""
    closed_end, normal = demo(0.012)[:40], demo(0.026)
    f = np.repeat(np.r_[closed_end, normal][:, None], 2, 1)
    b = episode_commands(f, np.array([40, 40 + len(normal)]))
    np.testing.assert_array_equal(b, np.r_[commands_from_motion(closed_end, settle=6), commands_from_motion(normal, settle=6)])
    assert b[39] == 1 and b[40] == 0 and b[40:].max() == 1


def test_stored_commands_are_the_labels_even_if_a_close_is_very_short():
    """A grasp that is given up after 5 steps, in one of the 42 Stove + Pan demonstrations: the motion rule still waits for it to settle."""
    b = np.r_[np.zeros(20), np.ones(5), np.zeros(30), np.ones(40), np.zeros(10)].astype(int)
    f = np.repeat(np.where(b == 1, 0.0, 0.04)[:, None], 2, axis=1).astype(np.float32)
    ends = np.array([len(b), 2 * len(b)])
    np.testing.assert_array_equal(episode_commands(np.r_[f, f], ends), np.r_[b, b])
    assert (recover_commands(f, "motion", settle=6) != b).sum() == 30
