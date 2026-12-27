import numpy as np
import pytest

from roboverse_learn.il.policies.h_a2a.gripper_commands import (
    BOTH,
    SETTLE,
    MotionRule,
    command_targets,
    commands_from_motion,
    episode_commands,
    positions_as_targets,
    recover_commands,
    with_commands,
)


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


def pushed():
    """
    A demonstration of stack_cube_near (mm per finger). The hand comes down on the edge of the cube, which pushes the first finger to 33 mm; the
    second one stays where it is. The command to close comes 12 steps later.
    """
    first = [40, 40, 40, 39.5, 37.8, 36.1, 34.4, 32.9, 33.8, *[40] * 10, 33.8, 22.2, 15.0, 14.8, 16.2, 17.6, 18.5, 19.1, 19.5, *[19.7] * 40]
    second = [*[40] * 12, 39.9, 39.7, 39.6, 39.6, 39.7, 39.9, 40, 33.8, 22.2, 15.0, 14.8, 16.2, 17.6, 18.5, 19.1, 19.5, *[19.7] * 40]
    return np.stack([first, second], axis=1) / 1000


def test_a_finger_that_the_object_pushes_aside_is_no_close():
    f, true = pushed(), np.r_[np.zeros(19), np.ones(49)].astype(int)
    alone = recover_commands(f, "motion", settle=6)
    np.testing.assert_array_equal(np.flatnonzero(np.diff(alone)) + 1, [7, 26])  # too early, and then a release while the cube is held
    np.testing.assert_array_equal(recover_commands(f, "motion", settle=6, both=BOTH), true)
    rule = MotionRule(both=BOTH)
    assert [rule(x) for x in f] == true.tolist()


def test_a_close_starts_with_the_first_finger_where_the_object_blocks_the_other():
    """Finger positions of a demonstration of Stove + Pan (mm per finger): the handle of the pan holds the second finger for five steps."""
    f = np.array([[40.0, 40.4], [39.9, 40.4], [40.0, 40.4], [39.5, 40.7], [37.3, 40.5], [33.8, 40.5], [30.1, 40.3], [26.3, 40.2], [24.8, 39.9], [20.9, 31.9],
                  [14.3, 22.5], [11.0, 16.4], [11.8, 15.6], [12.2, 15.2], [12.5, 14.9]]) / 1000
    rule = MotionRule(both=BOTH)
    assert np.argmax([rule(x) for x in f]) == 9  # both fingers have moved
    start = lambda b: int(np.flatnonzero(np.diff(b))[0]) + 1
    assert start(recover_commands(f, "motion", settle=6, both=BOTH)) == 6
    assert start(recover_commands(f, "motion", settle=6)) == 5  # without the condition, which counts from the widest opening


def test_a_close_is_not_dated_back_beyond_a_rest():
    """An object pushes one finger by 8 mm, the hand rests, then it closes: the close starts after the rest."""
    a = np.r_[np.full(5, 40.0), np.linspace(40, 32, 5)[1:], np.full(10, 32.0), np.linspace(32, 12, 6)[1:], np.full(8, 12.0)]
    b = np.r_[np.full(19, 40.0), np.linspace(40, 20, 6)[1:], np.full(8, 20.0)]
    np.testing.assert_array_equal(np.flatnonzero(np.diff(recover_commands(np.stack([a, b], axis=1) / 1000, "motion", settle=6, both=BOTH))) + 1, [19])


@pytest.mark.parametrize("width", [0.002, 0.012, 0.02, 0.026, 0.031])
def test_a_grasp_moves_both_fingers(width):
    """With both fingers on their way the additional condition changes nothing."""
    f = np.stack([demo(width, jitter=0.0002, seed=s) for s in (0, 1)], axis=1)
    np.testing.assert_array_equal(recover_commands(f, "motion", settle=6, both=BOTH), recover_commands(f, "motion", settle=6))


def test_commands_take_the_place_of_finger_positions_only():
    f, n = pushed().astype(np.float32), len(pushed())
    arm = np.random.default_rng(0).normal(size=(2 * n, 7)).astype(np.float32)
    action, ends = np.concatenate([np.r_[f, f], arm], axis=1), np.array([n, 2 * n])
    before = action.copy()
    out = with_commands(action, ends)
    np.testing.assert_array_equal(out[:, 2:], arm)
    np.testing.assert_array_equal(out[:, :2], np.tile(np.r_[np.full(19, 0.04), np.zeros(49)].astype(np.float32)[:, None], (2, 2)))
    np.testing.assert_array_equal(action, before)
    np.testing.assert_array_equal(with_commands(out, ends), out)  # a file with commands stays as it is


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
