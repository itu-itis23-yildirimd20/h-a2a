"""H-A2A v4: one flow, decoder with 7 regressed arm joints and one open / closed logit per step (CPU, fake batch)."""

import pytest
import torch

pytest.importorskip("hydra")
pytest.importorskip("torchcfm")

from roboverse_learn.il.policies.h_a2a.labels import binarize  # noqa: E402

from test_h_a2a_policy import FS, H, fake_batch, make_policy  # noqa: E402


@pytest.fixture(scope="module")
def policy():
    return make_policy("h_a2a_v4")[1]


def observations(batch):
    return {k: v[:, :8] for k, v in batch["obs"].items()}


def test_every_command_is_open_or_closed_and_follows_the_logit(policy):
    policy.eval()
    out = policy.predict_action(observations(fake_batch()))
    assert out["action"].shape == (6, H, 9)
    fingers = out["action"][..., :2]
    assert ((fingers == 0.0) | (fingers == torch.tensor(0.04))).all()
    torch.testing.assert_close(binarize(fingers[..., 0]), out["gripper_cmd"])
    torch.testing.assert_close(out["gripper_cmd"], (out["gripper_prob"] > 0.5).long())


def test_all_parts_receive_a_gradient(policy):
    policy.train()
    policy.zero_grad()
    policy.compute_loss(fake_batch()).backward()
    for name in ("history_action_encoder", "action_encoder", "action_decoder", "flow_net", "obs_projector"):
        grads = [p.grad.abs().sum() for p in getattr(policy, name).parameters() if p.grad is not None]
        assert grads and sum(grads) > 0, name


def test_loss_uses_the_state_of_the_gripper_not_its_change(policy):
    """Finger targets on the same side of 0.02 are the same label, and the last command does not enter the loss."""
    policy.eval()
    batch = fake_batch()

    def loss(b):
        torch.manual_seed(0)
        return policy.compute_loss(b)

    reference = loss(batch)
    half = {**batch, "action": batch["action"].clone()}
    closed = half["action"][..., :1] < 0.02
    half["action"][..., :2] = torch.where(closed, 0.007, 0.033)
    torch.testing.assert_close(loss(half), reference)
    earlier = {**batch, "action": batch["action"].clone()}
    earlier["action"][:, :FS, :2] = 0.04 - earlier["action"][:, :FS, :2]
    torch.testing.assert_close(loss(earlier), reference)


def test_arm_only_history_does_not_see_the_fingers():
    policy = make_policy("h_a2a_v4", "policy_config.history_source=arm")[1].eval()
    obs = observations(fake_batch())
    nobs = policy.normalizer.normalize(obs)
    z = policy._encode(nobs)[0]
    nobs["agent_pos"] = nobs["agent_pos"].clone()
    nobs["agent_pos"][..., :2] += 1.0
    torch.testing.assert_close(policy._encode(nobs)[0], z)
