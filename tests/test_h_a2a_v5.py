"""H-A2A v5: the arm part is A2A, the gripper head follows the arm path and does not train it (CPU, fake batch)."""

import pytest
import torch

pytest.importorskip("hydra")
pytest.importorskip("torchcfm")

from roboverse_learn.il.policies.h_a2a.labels import binarize  # noqa: E402

from test_h_a2a_policy import H, fake_batch, make_policy  # noqa: E402

HEADS = "heads."


@pytest.fixture(scope="module")
def pair():
    a2a, policy = make_policy("a2a")[1].eval(), make_policy("h_a2a_v5")[1].eval()
    missing = policy.load_state_dict(a2a.state_dict(), strict=False)
    assert not missing.unexpected_keys and all(k.startswith(HEADS) for k in missing.missing_keys)
    return a2a, policy


def observations(batch):
    return {k: v[:, :8] for k, v in batch["obs"].items()}


def test_arm_and_loss_are_those_of_a2a(pair):
    a2a, policy = pair
    batch = fake_batch()
    obs = observations(batch)
    reference = a2a.predict_action(dict(obs))["action"].float()
    torch.testing.assert_close(policy.predict_action(dict(obs))["action"][..., 2:], reference[..., 2:])
    policy.gripper_output = "flow"
    torch.testing.assert_close(policy.predict_action(dict(obs))["action"], reference)
    policy.gripper_output = "full"
    torch.manual_seed(1)
    reference = a2a.compute_loss(batch)
    torch.manual_seed(1)
    loss = policy.compute_loss(batch)
    m = policy.last_metrics
    torch.testing.assert_close(loss - sum(m[f"{name}_loss"] for name in policy.heads), reference, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("output", ["full", "scene", "path"])
def test_commands_are_open_or_closed_and_follow_the_logit(pair, output):
    pair[1].gripper_output = output
    out = pair[1].predict_action(observations(fake_batch()))
    pair[1].gripper_output = "full"
    fingers = out["action"][..., :2]
    assert out["action"].shape == (6, H, 9) and ((fingers == 0.0) | (fingers == torch.tensor(0.04))).all()
    torch.testing.assert_close(binarize(fingers[..., 0]), out["gripper_cmd"])
    torch.testing.assert_close(out["gripper_cmd"], (out["gripper_prob"] > 0.5).long())


def test_path_head_does_not_see_the_scene(pair):
    heads = pair[1].heads
    arm, now, fingers = torch.randn(2, H, 7), torch.randn(2, 7), torch.randn(2, 8, 2)
    cond = torch.randn(2, pair[1].latent_dim)
    torch.testing.assert_close(heads["path"](arm, now, fingers, cond), heads["path"](arm, now, fingers, cond + 1.0))
    assert not torch.allclose(heads["scene"](arm, now, fingers, cond), heads["scene"](arm, now, fingers, cond + 1.0))


def test_gripper_loss_trains_only_the_heads(pair):
    a2a, policy = pair
    batch = fake_batch()
    grads = []
    for model in (a2a, policy):
        model.zero_grad()
        torch.manual_seed(1)
        model.compute_loss(batch).backward()
        grads.append({k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})
    for k, g in grads[0].items():
        torch.testing.assert_close(grads[1][k], g, atol=1e-6, rtol=1e-3)
    heads = {k: g for k, g in grads[1].items() if k.startswith(HEADS)}
    assert len(heads) == sum(k.startswith(HEADS) for k, _ in policy.named_parameters()) and all(g.abs().sum() > 0 for g in heads.values())


def test_labels_are_commands_also_where_the_targets_are_finger_positions(pair):
    policy = pair[1]

    def losses(batch):
        out = {}
        for policy.gripper_labels in ("threshold", "motion"):
            torch.manual_seed(1)
            policy.compute_loss(batch)
            out[policy.gripper_labels] = policy.last_metrics["full_loss"]
        return out

    batch = fake_batch()
    commands = losses(batch)
    assert commands["motion"] == commands["threshold"]
    fingers = batch["action"][..., :2]
    fingers[fingers == 0] = 0.025  # the fingers stop at a wide object: the 0.02 rule reads "open"
    positions = losses(batch)
    assert positions["motion"] != positions["threshold"]


def test_heads_run_in_full_precision_in_mixed_precision_training(pair):
    policy = pair[1]
    seen = []
    hook = policy.heads["full"].walk.register_forward_hook(lambda module, args, out: seen.append((args[0].dtype, args[1].dtype, out[0].dtype)))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = policy.compute_loss(fake_batch())
    hook.remove()
    policy.zero_grad()
    loss.backward()
    assert seen == [(torch.float32,) * 3]
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)


def test_a_later_step_does_not_change_an_earlier_decision(pair):
    """The head walks along the path, so the decision at step i depends on the path up to step i only."""
    head = pair[1].heads["scene"]
    torch.manual_seed(0)
    arm, now, fingers, cond = torch.randn(2, H, 7), torch.randn(2, 7), torch.randn(2, 8, 2), torch.randn(2, pair[1].latent_dim)
    changed = arm.clone()
    changed[:, 5:] += 1.0
    a, b = head(arm, now, fingers, cond), head(changed, now, fingers, cond)
    torch.testing.assert_close(a[:, :5], b[:, :5])
    assert not torch.allclose(a[:, 5:], b[:, 5:])
