"""
H-A2A policy, configs and runner hook, on CPU with a fake batch.
Run from the repo root:  python -m pytest tests/test_h_a2a_policy.py -q
Needs the IL environment (hydra, torchcfm, torchvision); skipped where they are missing.
"""

import pathlib

import numpy as np
import pytest
import torch

hydra = pytest.importorskip("hydra")
pytest.importorskip("torchcfm")
pytest.importorskip("torchvision")

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from roboverse_learn.il.policies.h_a2a.labels import binarize, event_labels  # noqa: E402
from roboverse_learn.il.policies.h_a2a.sampling import create_oversampled_dataloader  # noqa: E402

CONFIG_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "roboverse_learn" / "il" / "configs")
IMG = 64
B, T, H, NOBS = 6, 16, 8, 8
FS = NOBS - 1

if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", eval, replace=True)

VARIANTS = ["h_a2a", "h_a2a_rho1", "h_a2a_rho8", "h_a2a_fullhist", "h_a2a_lambda05", "h_a2a_lambda20", "a2a_bce"]


def load_cfg(policy, *overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(
            config_name="default_runner",
            overrides=[f"policy_config={policy}", f"shape_meta.obs.head_cam.shape=[3,{IMG},{IMG}]", *overrides],
        )


def make_policy(policy, *overrides):
    cfg = load_cfg(policy, *overrides)
    model = hydra.utils.instantiate(cfg.policy_config)
    from roboverse_learn.il.utils.normalize_util import get_image_range_normalizer
    from roboverse_learn.il.utils.normalizer import LinearNormalizer

    rng = np.random.default_rng(0)
    act = rng.normal(size=(500, 9)).astype(np.float32) * 0.3
    act[:, 0:2] = rng.choice([0.0, 0.04], size=(500, 1))
    norm = LinearNormalizer()
    norm.fit(data={"action": act, "agent_pos": act.copy()}, last_n_dims=1, mode="limits")
    norm["head_cam"] = get_image_range_normalizer()
    model.set_normalizer(norm)
    return cfg, model


def fake_batch(close_at=(None, FS, FS + 2, FS + 7, FS + 9, 0)):
    torch.manual_seed(0)
    action = torch.randn(B, T, 9) * 0.3
    action[..., 0:2] = 0.04
    for i, c in enumerate(close_at):
        if c is not None:
            action[i, c:, 0:2] = 0.0
    agent_pos = action.clone()
    agent_pos[..., 0:2] = agent_pos[..., 0:2] * 0.5 + 0.01  # measured != commanded
    return {"obs": {"head_cam": torch.rand(B, T, 3, IMG, IMG), "agent_pos": agent_pos}, "action": action, "gripper_closed": (action[..., 0] < 0.02).long()}


# --------------------------------------------------------------------------- configs

@pytest.mark.parametrize("name", VARIANTS + ["a2a_os"])
def test_configs_compose(name):
    pc = load_cfg(name).policy_config
    expected = {
        "h_a2a": dict(gripper_head="event", history_source="arm", lambda_g=1.0, oversample_rho=4),
        "h_a2a_rho1": dict(oversample_rho=1),
        "h_a2a_rho8": dict(oversample_rho=8),
        "h_a2a_fullhist": dict(history_source="full", oversample_rho=4),
        "h_a2a_lambda05": dict(lambda_g=0.5),
        "h_a2a_lambda20": dict(lambda_g=2.0),
        "a2a_bce": dict(gripper_head="bce", oversample_rho=4),
        "a2a_os": dict(oversample_rho=4),
    }[name]
    for k, v in expected.items():
        assert pc[k] == v, (name, k, pc[k])
    target = pc["_target_"]
    if name == "a2a_os":
        assert target.endswith("A2AImagePolicy") and not target.endswith("HA2AImagePolicy")
    else:
        assert target.endswith("HA2AImagePolicy")
    # A2A's own loss weights stay untouched
    assert pc.consistency_weight == 1 and pc.action_ae.enc_recon_weight == 0.5 and pc.action_ae.flow_recon_weight == 0.5


def test_a2a_os_instantiates_released_policy():
    cfg = load_cfg("a2a_os")
    model = hydra.utils.instantiate(cfg.policy_config)
    assert type(model).__name__ == "A2AImagePolicy"


# --------------------------------------------------------------------------- training step

@pytest.mark.parametrize("name", ["h_a2a", "h_a2a_fullhist", "a2a_bce"])
def test_loss_backward(name):
    _, model = make_policy(name)
    model.train()
    loss = model.compute_loss(fake_batch())
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    for mod in ["gripper_net", "flow_net", "b_embed", "history_action_encoder", "action_encoder", "action_decoder"]:
        grads = [p.grad for p in getattr(model, mod).parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), mod
    m = model.last_metrics
    assert m["switch_frac"] == pytest.approx(3 / 6)  # windows closing at a_t, a_{t+2}, a_{t+7}
    assert "event_acc" in m if name != "a2a_bce" else "bce_acc" in m


def test_arm_only_in_flow():
    _, model = make_policy("h_a2a")
    assert model.finger_dims == [0, 1] and model.arm_dims == list(range(2, 9))  # RoboVerse order
    assert model.history_action_encoder.action_dim == 7
    assert model.action_encoder.action_dim == 7 and model.action_decoder.action_dim == 7
    assert model.gripper_net[-1].out_features == H + 1
    _, full = make_policy("h_a2a_fullhist")
    assert full.history_action_encoder.action_dim == 9


def test_short_training_lowers_gripper_loss():
    _, model = make_policy("h_a2a")
    model.train()
    batch = fake_batch()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    first = None
    for _ in range(25):
        opt.zero_grad()
        model.compute_loss(batch).backward()
        opt.step()
        first = first if first is not None else model.last_metrics["gripper_loss"]
    assert model.last_metrics["gripper_loss"] < first


# --------------------------------------------------------------------------- inference

@pytest.mark.parametrize("name", ["h_a2a", "a2a_bce"])
def test_predict_action_shapes_and_binary_fingers(name):
    _, model = make_policy(name)
    model.eval()
    model.reset()
    out = model.predict_action(fake_batch()["obs"])
    assert out["action"].shape == (B, H, 9) and out["action_pred"].shape == (B, H, 9)
    fingers = out["action"][..., 0:2]
    assert torch.all((fingers == 0.0) | (fingers == 0.04))
    assert torch.equal(fingers[..., 0], fingers[..., 1])
    assert torch.isfinite(out["action"]).all()


def test_event_head_switches_at_most_once_and_keeps_state():
    _, model = make_policy("h_a2a")
    model.eval()
    model.reset()
    obs = fake_batch()["obs"]
    out = model.predict_action(obs)
    seq = torch.cat([torch.zeros(B, 1, dtype=torch.long), out["gripper_cmd"]], dim=1)  # starts open
    assert ((seq[:, 1:] != seq[:, :-1]).sum(dim=1) <= 1).all()
    assert torch.equal(model._b_prev, out["gripper_cmd"][:, -1])
    model.reset()
    assert model._b_prev is None


def test_forced_switch_from_head():
    """Force the head's logits to 'switch at step 3': fingers must close from step 3 on."""
    _, model = make_policy("h_a2a")
    model.eval()
    model.reset()
    with torch.no_grad():
        last = model.gripper_net[-1]
        last.weight.zero_()
        last.bias.fill_(-20.0)
        last.bias[3] = 20.0
    out = model.predict_action(fake_batch()["obs"])
    assert out["k_hat"].tolist() == [3] * B
    assert out["gripper_cmd"][0].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    assert out["action"][0, :, 0].tolist() == pytest.approx([0.04, 0.04] + [0.0] * 6)
    # the next chunk starts closed: "switch at 3" now means re-open at step 3
    out2 = model.predict_action(fake_batch()["obs"])
    assert out2["gripper_cmd"][0].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]


def test_open_loop_b_prev_override():
    _, model = make_policy("h_a2a")
    model.eval()
    model.reset()
    obs = dict(fake_batch()["obs"])
    obs["gripper_cmd_prev"] = torch.ones(B, dtype=torch.long)
    with torch.no_grad():
        last = model.gripper_net[-1]
        last.weight.zero_()
        last.bias.fill_(-20.0)
        last.bias[0] = 20.0  # no switch
    out = model.predict_action(obs)
    assert out["gripper_cmd"].eq(1).all()  # stays closed
    assert model._b_prev is None  # override does not touch the closed-loop state


# --------------------------------------------------------------------------- runner hook

class _FakeSampler:
    def __init__(self, action, indices):
        self.replay_buffer = {"action": action}
        self.indices = indices
        self.sequence_length = T


class _FakeDataset:
    def __init__(self, action, indices):
        self.sampler = _FakeSampler(action, indices)

    def __len__(self):
        return len(self.sampler.indices)

    def __getitem__(self, idx):
        return np.asarray(idx)


def test_oversampled_dataloader_contract():
    n = 400
    action = np.zeros((n, 9), dtype=np.float32)
    action[:, 0:2] = 0.04
    action[200:, 0:2] = 0.0  # one grasp at row 200
    starts = np.arange(-(NOBS - 1), n - T + H)
    indices = np.stack(
        [np.clip(starts, 0, None), np.minimum(starts + T, n), np.clip(-starts, 0, None), T - np.clip(starts + T - n, 0, None)],
        axis=1,
    )
    ds = _FakeDataset(action, indices)
    dl = create_oversampled_dataloader(ds, rho=4, batch_size=32, num_workers=0, shuffle=True, pin_memory=True, persistent_workers=False, verbose=False)
    batches = list(dl)
    assert len(batches) == len(ds) // 32
    assert all(b.shape == (32,) for b in batches)


def test_labels_agree_with_policy_slices():
    batch = fake_batch()
    k, b = event_labels(batch["action"], n_obs_steps=NOBS, chunk=H)
    assert k.tolist() == [0, 1, 3, 8, 0, 0]
    assert b.tolist() == [0, 0, 0, 0, 0, 1]
    assert binarize(batch["action"][:, FS - 1, 0]).tolist() == b.tolist()
