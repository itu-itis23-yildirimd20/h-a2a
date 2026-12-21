"""H-A2A v2 candidates: configs, soft targets, stop-gradient, dropout, loss/backward and inference (CPU, fake batch)."""

import pytest
import torch

pytest.importorskip("hydra")
pytest.importorskip("torchcfm")
pytest.importorskip("torchvision")

from test_h_a2a_policy import fake_batch, load_cfg, make_policy  # noqa: E402

from roboverse_learn.il.policies.h_a2a.h_a2a_v2_policy import HA2AV2ImagePolicy, smooth_event_targets  # noqa: E402

V2 = {
    "h_a2a_v2a": dict(head_stop_grad=True, head_dropout=0.0, label_smooth_sigma=0.0),
    "h_a2a_v2b": dict(head_stop_grad=False, head_dropout=0.3, label_smooth_sigma=1.0),
    "h_a2a_v2c": dict(head_stop_grad=True, head_dropout=0.3, label_smooth_sigma=1.0),
}


@pytest.mark.parametrize("name", list(V2))
def test_v2_configs(name):
    pc = load_cfg(name).policy_config
    assert pc._target_.endswith("HA2AV2ImagePolicy")
    assert pc.oversample_rho == 1 and pc.gripper_head == "event" and pc.history_source == "arm"
    assert list(pc.finger_dims) == [0, 1] and pc.lambda_g == 1.0
    for k, v in V2[name].items():
        assert pc.get(k, {"head_stop_grad": False, "head_dropout": 0.0, "label_smooth_sigma": 0.0}[k]) == v


def test_smooth_targets():
    k = torch.tensor([0, 1, 4, 8])
    t = smooth_event_targets(k, 9, 1.0)
    assert torch.allclose(t.sum(1), torch.ones(4))
    assert t[0, 0] == 1 and t[1:, 0].abs().max() == 0  # no-switch one-hot; switch rows put nothing on k=0
    assert t[2].argmax() == 4 and torch.isclose(t[2, 3], t[2, 5])  # symmetric around k*
    assert t[1].argmax() == 1 and t[3].argmax() == 8  # truncated at the ends, still peaked at k*
    assert torch.equal(smooth_event_targets(k, 9, 0.0), torch.nn.functional.one_hot(k, 9).float())


@pytest.mark.parametrize("name", list(V2))
def test_v2_loss_backward_and_inference(name):
    _, model = make_policy(name)
    assert isinstance(model, HA2AV2ImagePolicy)
    model.train()
    loss = model.compute_loss(fake_batch())
    assert torch.isfinite(loss)
    loss.backward()
    assert model.gripper_net[-1].weight.grad is not None
    model.eval()
    model.reset()
    b = fake_batch()
    out = model.predict_action({k: v[:, :8] for k, v in b["obs"].items()})
    assert out["action"].shape == (6, 8, 9)
    f = out["action"][..., 0]
    assert torch.all(torch.isclose(f, torch.zeros_like(f)) | torch.isclose(f, torch.full_like(f, 0.04)))
    assert model.decision_rho == 1.0
    if V2[name]["head_dropout"] > 0:
        assert any(isinstance(m, torch.nn.Dropout) for m in model.gripper_net)


def test_stop_grad_keeps_encoder_out_of_the_head_loss():
    _, model = make_policy("h_a2a_v2a")
    model.train()
    b = fake_batch()
    nobs = model.normalizer.normalize(b["obs"])
    from roboverse_learn.il.policies.h_a2a.labels import event_labels

    k, bp = event_labels(b["action"], n_obs_steps=8, chunk=8, finger_idx=0)
    _, _, head_in = model._encode(nobs, bp)
    g = torch.nn.functional.cross_entropy(model.gripper_net(head_in), k)
    g.backward()
    enc_grads = [p.grad for p in model.obs_encoder.parameters() if p.requires_grad]
    assert all(gr is None or gr.abs().max() == 0 for gr in enc_grads)
    assert model.b_embed.weight.grad is not None and model.b_embed.weight.grad.abs().max() > 0


def test_v2_without_options_matches_h_a2a_loss():
    torch.manual_seed(0)
    _, a = make_policy("h_a2a_rho1")
    torch.manual_seed(0)
    _, b = make_policy("h_a2a_v2a")
    b.load_state_dict(a.state_dict())
    b.head_stop_grad = False
    a.eval(); b.eval()
    torch.manual_seed(1)
    la = a.compute_loss(fake_batch())
    torch.manual_seed(1)
    lb = b.compute_loss(fake_batch())
    assert torch.isclose(la, lb, atol=1e-5)
