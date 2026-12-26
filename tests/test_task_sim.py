"""Pure helpers of the multi-task scripts (no simulator)."""

import copy
import pathlib
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))

from state_study import H, NOBS, T, window_rows  # noqa: E402
from demo_augment import disturb, shift_profile, smooth_noise  # noqa: E402
from task_sim import ARM, JOINTS, ROBOT, SPECS, action_dict, action_matrix, pose_features, sample_states, state_file, trim_still_tail  # noqa: E402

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


def test_unturned_states_have_no_rotation_in_the_boxes_and_the_same_positions():
    data, boxes = fake_file(), {"pan": (-0.05, 0.05, 0.1, 0.2)}
    for e in data["franka"]:
        e["init_state"]["pan"]["rot"], e["init_state"]["stove"]["rot"] = [0.8, 0, 0, 0.6], [0.6, 0, 0, 0.8]
    states = sample_states(data, boxes, 5, 1, unturned=True)
    assert all(s["pan"]["rot"] == [1.0, 0.0, 0.0, 0.0] for s in states)
    assert all(s["stove"]["rot"] == [0.6, 0, 0, 0.8] for s in states)  # not in a box
    np.testing.assert_array_equal([s["pan"]["pos"] for s in states], [s["pan"]["pos"] for s in sample_states(data, boxes, 5, 1)])


def test_unseen_states_of_the_near_cubes_have_their_own_files(monkeypatch, tmp_path):
    import task_sim

    near = SPECS["stack_cube_near"]
    data = {ROBOT: [{"init_state": {ROBOT: {"dof_pos": {j: np.array([0.1 * i], np.float32) for j in ARM}}, "cube": {"pos": [0, 0, 0.02], "rot": [i]}, "base": {"pos": [0, 0, 0.02], "rot": [-i]}}} for i in range(1000)]}
    monkeypatch.setattr(task_sim, "ROOT", tmp_path)
    monkeypatch.setattr(task_sim, "read_traj", lambda path: data)
    (tmp_path / near.traj).parent.mkdir(parents=True)
    files = {split: state_file(near, split) for split in ("dev", "test")}
    assert [(pathlib.Path(p).name, span) for p, span in files.values()] == [("franka_near_dev100_v2.pkl", (0, 100)), ("franka_near_test100_v2.pkl", (0, 100))]
    assert state_file(near, "demos") == (near.traj, (0, 100))
    first = []
    for path, _ in files.values():
        with open(tmp_path / path, "rb") as f:
            states = [e["init_state"] for e in pickle.load(f)[ROBOT]]
        assert len(states) == 100 and all(s[name]["rot"] == [1.0, 0.0, 0.0, 0.0] for s in states for name in near.boxes)
        for name, (x0, x1, y0, y1) in near.boxes.items():
            xy = np.array([s[name]["pos"][:2] for s in states])
            assert (xy >= [x0, y0]).all() and (xy <= [x1, y1]).all() and np.ptp(xy, 0).min() > 0.04
        first.append(states[0]["cube"]["pos"])
    assert first[0] != first[1]  # dev and test do not share their starts


def test_every_task_has_separate_training_dev_and_test_states():
    for s in SPECS.values():
        if s.boxes is None:
            spans = [s.demos, s.dev_demos, s.test_demos]
            used = [i for lo, hi in spans for i in range(lo, hi)]
            assert len(used) == len(set(used))


def test_only_the_motionless_end_of_a_demonstration_is_cut():
    move = np.linspace(0, 1, 11)[:, None] * np.ones(9)
    padded = np.concatenate([move[:5], move[4:5], move[4:5], move[5:], np.repeat(move[-1:], 40, axis=0)])
    np.testing.assert_array_equal(trim_still_tail(padded), padded[:13])  # the pause in the middle stays
    np.testing.assert_array_equal(trim_still_tail(move), move)
    assert len(trim_still_tail(np.ones((20, 9)))) == 1
    release = np.repeat(move[-1:], 6, axis=0)
    release[:3, :2] = 0.0  # only the fingers move
    assert len(trim_still_tail(release)) == 4


def test_pose_features_do_not_depend_on_the_quaternion_sign_or_a_quarter_turn_of_a_cube():
    def pose(yaw, sign=1.0):
        return np.r_[0.1, 0.2, 0.3, sign * np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])]

    np.testing.assert_allclose(pose_features(pose(0.4), False), pose_features(pose(0.4, -1.0), False))
    assert pose_features(pose(0.4), False).shape == (7,)
    a, b, c = (pose_features(pose(y), True) for y in (0.4, 0.4 + np.pi / 2, 0.8))
    np.testing.assert_allclose(a[7:], b[7:], atol=1e-12)
    assert not np.allclose(a[7:], c[7:])


def test_the_state_study_reaches_the_flow_through_a_nonlinear_object_encoder():
    """With a linear path the flow condition of two poses would average to that of the pose in between."""
    torch = pytest.importorskip("torch")
    from state_study import make_policy, width_overrides

    policy, _ = make_policy("a2a", 14, width_overrides(32))
    obs = {"objects": torch.stack([torch.zeros(14), torch.ones(14), 2 * torch.ones(14)]), "agent_pos": torch.zeros(3, 9)}
    a, mid, b = policy.obs_encoder(obs)
    assert a.shape == (265,) and not torch.allclose((a + b) / 2, mid, atol=1e-3)


def test_select_episodes_keeps_whole_episodes_in_order():
    from state_study import select_episodes

    data = {k: np.arange(9)[:, None] for k in ("state", "objects", "action")} | {"ends": np.array([2, 5, 9]), "info": "[]"}
    out = select_episodes(data, [True, False, True])
    assert out["ends"].tolist() == [2, 6]
    for k in ("state", "objects", "action"):
        assert out[k][:, 0].tolist() == [0, 1, 5, 6, 7, 8]


def fake_demo():
    a = np.repeat(np.linspace(0, 1, 60)[:, None], 9, 1)  # every arm target is different, so a label can be traced to its step
    a[:, :2] = 0.04
    a[20:45, :2] = 0.0
    return a


def test_disturbed_replay_without_noise_only_waits_at_the_switches():
    a = fake_demo()
    labels, executed = disturb(a, np.random.default_rng(3), arm_std=0.0, max_delay=8)
    np.testing.assert_array_equal(labels[:, 2:], executed[:, 2:])
    steps = np.searchsorted(a[:, 2], labels[:, 2])
    assert set(steps) == set(range(60)) and (np.diff(steps) >= 0).all()
    waits = {t: int((steps == t).sum()) - 1 for t in range(60)}
    assert {t for t, n in waits.items() if n} <= {20, 45} and max(waits.values()) <= 8 and sum(waits.values()) > 0
    np.testing.assert_array_equal(labels, a[steps])  # the label is always the demonstrated command
    late = labels[:, 0] != executed[:, 0]
    assert late.sum() == waits[20] + waits[45] and set(steps[late]) <= {20, 45}
    for t in (20, 45):  # late steps come first, then the switch happens
        assert list(late[steps == t]) == [True] * waits[t] + [False]


def test_disturbed_replay_changes_the_executed_arm_only():
    a = fake_demo()
    labels, executed = disturb(a, np.random.default_rng(0), arm_std=0.02, max_delay=0)
    np.testing.assert_array_equal(labels, a)
    np.testing.assert_array_equal(executed[:, :2], a[:, :2])
    assert 0.0 < np.abs(executed[:, 2:] - a[:, 2:]).max() < 0.1


def test_smooth_noise_is_smooth_and_has_the_wanted_size():
    x = smooth_noise(np.random.default_rng(0), 20000, std=0.02)
    assert 0.02 * 0.5 < x.std() < 0.02 * 0.65  # amplitude uniform in 0..1: rms 1/sqrt(3) at the knots, less between them
    assert np.abs(np.diff(x, axis=0)).std() < 0.01
    np.testing.assert_array_equal(x[0], 0.0)


def test_shift_follows_the_grasped_object_and_then_the_target():
    a = np.zeros((300, 9))
    a[:, :2] = 0.04
    for lo, hi in ((50, 100), (150, 158), (180, 270)):  # knob, a grasp that slips, second try
        a[lo:hi, :2] = 0.0
    pan, stove = np.array([0.02, -0.01]), np.zeros(2)
    x = shift_profile(a, SPECS["stove_pan"], pan, stove)
    np.testing.assert_array_equal(x[:101], 0.0)
    np.testing.assert_allclose(x[140:192], np.tile(pan, (52, 1)))
    np.testing.assert_allclose(x[258:], 0.0, atol=1e-12)
    assert (np.abs(np.diff(x, axis=0)) < 1e-3).all()
    plate = np.array([0.0, 0.03])
    y = shift_profile(a[140:290], SPECS["bowl"], pan, plate)
    np.testing.assert_array_equal(y[0], 0.0)
    np.testing.assert_allclose(y[118:], np.tile(plate, (len(y) - 118, 1)))


def test_finger_positions_are_those_of_the_next_step():
    from demo_augment import finger_positions

    q = np.zeros((4, 9), np.float32)
    q[:, :2] = np.array([0.0, 0.03, 0.042, 0.02])[:, None]
    np.testing.assert_allclose(finger_positions(q)[:, 0], [0.03, 0.04, 0.02, 0.02])  # 0.042 is out of range


@pytest.mark.parametrize("lost", [False, True])
def test_lost_commands_change_the_finger_labels_only(lost):
    """The robot executes the recovered commands either way; without them the labels are the finger positions of the file."""
    from demo_augment import Augment, episodes

    fingers = np.r_[np.full(10, 0.04), 0.03, np.full(20, 0.012), 0.03, np.full(8, 0.04)]
    joints = np.linspace(0, 1, len(fingers))
    demo = [{"dof_pos_target": {j: (f if "finger" in j else q) for j in JOINTS}} for f, q in zip(fingers, joints)]
    init = [{"robots": {ROBOT: {"dof_pos": {j: 0.0 for j in ARM}}}}]
    seen = []

    def record(state, labels, executed):
        seen.append((labels, executed))
        return {}, True

    rows = list(episodes(None, SPECS["bowl"], init, [demo], [0], "motion", Augment(), record, lost=lost))
    (labels, executed), = seen
    assert rows[0][0]["kept"] and set(np.unique(executed[:, :2])) == {0.0, 0.04}
    np.testing.assert_allclose(labels[:, 2:], executed[:, 2:])
    np.testing.assert_allclose(labels[:, 0], fingers[: len(labels)] if lost else executed[:, 0])


def yaw_quat(angle):
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def test_a_turned_cube_is_aligned_with_the_table_by_the_smallest_turn():
    from demo_augment import quarter_turn

    for degrees in (0, 10, 44, 46, 80, 90, 135.5, 180, -30, -170):
        turn = np.degrees(quarter_turn(yaw_quat(np.radians(degrees))))
        assert abs(turn) <= 45 and abs((degrees + turn + 45) % 90 - 45) < 1e-6, (degrees, turn)


def test_the_hand_keeps_its_place_at_a_cube_that_is_moved_and_turned():
    from demo_augment import quarter_turn, shift_path

    class Hand:  # the first four joints are x, y, z and the angle
        pose = staticmethod(lambda q: (q[:3].copy(), yaw_quat(q[3])))
        turned = staticmethod(lambda quat, angle: yaw_quat(2 * np.arctan2(quat[3], quat[0]) + angle))
        solve = staticmethod(lambda q, pos, quat: (np.r_[pos, 2 * np.arctan2(quat[3], quat[0]), q[4:]], 0.0))

    def in_frame_of(point, center, angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, s], [-s, c]]) @ (point - center)

    cube, base, angle = np.array([0.2, 0.1]), np.array([-0.1, 0.15]), np.radians(30)
    actions = np.zeros((200, 9))
    actions[:, :2] = 0.04
    actions[60:140, :2] = 0.0
    actions[:, 2:4] = np.linspace([0.0, 0.0], cube + [0.004, -0.003], 200)
    actions[50:75, 2:4], actions[125:, 2:4] = cube + [0.004, -0.003], base + [0.006, 0.001]
    actions[50:, 5] = angle + 0.02
    shift = {"cube": np.array([-0.19, -0.18]), "base": np.array([0.11, -0.07])}
    turn = quarter_turn(yaw_quat(angle))
    moved = shift_path(Hand, SPECS["stack_cube_near"], actions, shift, turn, cube)
    np.testing.assert_allclose(moved[60, 5] - (angle + turn), 0.02)
    np.testing.assert_allclose(in_frame_of(moved[60, 2:4], cube + shift["cube"], angle + turn), in_frame_of(actions[60, 2:4], cube, angle))
    # the cube, wherever it is in the hand, ends beside the base as in the demonstration
    held = lambda path, t, a: path[t, 2:4] - (path[60, 2:4] - a)  # noqa: E731
    np.testing.assert_allclose(held(moved, 140, cube + shift["cube"]) - (base + shift["base"]), held(actions, 140, cube) - base, atol=1e-9)
    np.testing.assert_allclose(moved[0], actions[0])
    np.testing.assert_allclose(moved[:, 4], actions[:, 4])


def test_near_cubes_are_trained_on_moved_demonstrations_only(monkeypatch):
    import demo_augment

    demo = [{"dof_pos_target": {j: (f if "finger" in j else 0.0) for j in JOINTS}} for f in np.r_[np.full(30, 0.04), np.zeros(30)]]
    init = [{"robots": {ROBOT: {"dof_pos": {j: 0.0 for j in ARM}}}, "name": "file"}]
    monkeypatch.setattr(demo_augment, "HandIK", lambda env: None)
    monkeypatch.setattr(demo_augment, "move_demo", lambda ik, spec, state, actions, rng, arm: ({"name": "moved"}, actions))
    rows = {key: [(r["copy"], log) for r, log in demo_augment.episodes(None, SPECS[key], init, [demo], [0], "motion", demo_augment.Augment(), lambda s, lab, ex: (s["name"], True))] for key in ("stack_cube", "stack_cube_near")}
    assert rows == {"stack_cube": [(0, "file")], "stack_cube_near": [(1, "moved")]}


def test_finger_contacts_resist_twisting_only_where_the_task_says_so():
    import mujoco

    from task_sim import set_finger_condim

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <body name="franka/panda_leftfinger"><geom size="0.01"/><geom size="0.01"/></body>
        <body name="chefmate_8_frypan/object"><geom size="0.01"/></body></worldbody></mujoco>""")
    set_finger_condim(model, 4)
    assert model.geom_condim.tolist() == [4, 4, 3]
    assert {key: spec.finger_condim for key, spec in SPECS.items()} == {"bowl": 3, "stove_pan": 3, "stack_cube": 3, "stack_cube_300": 3, "stack_cube_near": 3, "stove_pan_firm": 4}
    # the same demonstrations and unseen starts as before
    assert state_file(SPECS["stove_pan_firm"], "demos") == state_file(SPECS["stove_pan"], "demos")


def test_tilt_ignores_turns_about_the_vertical():
    from contact_study import tilt

    quaternion = lambda axis, deg: [np.cos(np.radians(deg) / 2), *(np.sin(np.radians(deg) / 2) * np.eye(3)[axis])]  # noqa: E731
    np.testing.assert_allclose(tilt(np.array([quaternion(0, 0), quaternion(0, 33), quaternion(1, -20), quaternion(2, 70)])), [0, 33, 20, 0], atol=1e-6)
    # objects whose own frame lies on its side at the start, as the pan of LIBERO
    w, x, y, z = quaternion(0, 90)
    np.testing.assert_allclose(tilt(np.array([[w, x, y, z], quaternion(0, 100)])), [0, 10], atol=1e-6)
