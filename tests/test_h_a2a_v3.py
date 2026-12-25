"""H-A2A v3: label recomputation, late-switch augmentation, arm-conditioned head (CPU, fake batch)."""

import pytest
import torch

pytest.importorskip("hydra")
pytest.importorskip("torchcfm")

from roboverse_learn.il.policies.h_a2a.h_a2a_v3_policy import switch_labels  # noqa: E402
from roboverse_learn.il.policies.h_a2a.labels import binarize, event_labels  # noqa: E402

from test_h_a2a_policy import FS, H, fake_batch, make_policy  # noqa: E402


def test_switch_labels_agree_with_event_labels_and_correct_a_missed_switch():
    batch = fake_batch()
    k, b_prev = event_labels(batch["action"])
    b_future = binarize(batch["action"][:, FS : FS + H, 0])
    torch.testing.assert_close(switch_labels(b_future, b_prev), k)
    # demo closed long ago (window 5) but our gripper is still open: close at the first step
    assert switch_labels(b_future[5:6], torch.tensor([0])).item() == 1
    # demo is open and our gripper is closed: open at the first step
    assert switch_labels(b_future[0:1], torch.tensor([1])).item() == 1


def test_flip_changes_only_the_fingers_and_agrees_with_the_new_command():
    _, model = make_policy("h_a2a_v3")
    model.prev_flip_prob = 0.999999
    pos = fake_batch()["obs"]["agent_pos"]
    b_prev = torch.tensor([0, 1, 0, 1, 0, 1])
    new_pos, new_b = model._flip_previous(pos, b_prev)
    torch.testing.assert_close(new_b, 1 - b_prev)
    torch.testing.assert_close(new_pos[..., 2:], pos[..., 2:])
    assert (new_pos[new_b == 1][:, :8, :2] < 0.02).all() and (new_pos[new_b == 0][:, :8, :2] >= 0.02).all()


def test_loss_backward_and_inference_shapes():
    cfg, model = make_policy("h_a2a_v3")
    assert model.arm_conditioned and model.prev_flip_prob == pytest.approx(0.3) and cfg.policy_config.oversample_rho == 1
    batch = fake_batch()
    model.train()
    model.compute_loss(batch).backward()
    assert model.gripper_net[0].weight.grad.abs().sum() > 0
    model.eval()
    model.reset()
    out = model.predict_action({k: v[:, :8] for k, v in batch["obs"].items()})
    assert out["action"].shape == (6, 8, 9)
    fingers = out["action"][..., :2]
    assert ((fingers == 0.0) | (fingers == torch.tensor(0.04))).all()


def test_without_its_two_options_v3_loss_equals_v2b():
    _, v3 = make_policy("h_a2a_v3")
    _, v2 = make_policy("h_a2a_v2b")
    v3.prev_flip_prob, v3.arm_conditioned = 0.0, False
    v3.gripper_net[0] = v2.gripper_net[0]
    v3.load_state_dict(v2.state_dict())
    v2.eval(), v3.eval()
    batch = fake_batch()
    torch.manual_seed(1)
    a = v2.compute_loss(batch)
    torch.manual_seed(1)
    torch.testing.assert_close(v3.compute_loss(batch), a)
