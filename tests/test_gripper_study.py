"""Study of the gripper networks on a frozen arm: labels, both questions, and an arm that no network changes (CPU, fake episode)."""

import pathlib
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("hydra")
pytest.importorskip("torchcfm")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))

import state_study as study  # noqa: E402
from gripper_study import HEADS, Head, Policy, fit, training_set  # noqa: E402

from roboverse_learn.il.policies.h_a2a.labels import decode_events  # noqa: E402
from roboverse_learn.il.utils.normalizer import LinearNormalizer  # noqa: E402

STEPS, CLOSE, OPEN = 60, 20, 45


@pytest.fixture(scope="module")
def arm_and_data():
    rng = np.random.default_rng(0)
    action = np.cumsum(rng.normal(0, 0.01, (STEPS, 9)), 0).astype(np.float32)
    action[:, :2] = 0.04
    action[CLOSE:OPEN, :2] = 0.0
    data = {"state": action + 0.001, "objects": rng.normal(0, 1, (STEPS, 14)).astype(np.float32), "action": action, "ends": np.array([STEPS])}
    policy, _ = study.make_policy("h_a2a_v5", 14, study.width_overrides(32))
    norm = LinearNormalizer()
    norm.fit({"action": data["action"], "agent_pos": data["state"], "objects": data["objects"]}, last_n_dims=1, mode="limits")
    policy.set_normalizer(norm)
    return policy.eval(), data


def test_labels_of_both_questions_agree(arm_and_data):
    x = training_set(*arm_and_data)
    torch.testing.assert_close(decode_events(x["k"], x["prev"]), x["closed"])  # one switch per chunk at most in this episode
    assert set(x["k"].tolist()) == set(range(study.H + 1)) and set(x["prev"].tolist()) == {0, 1}


@pytest.mark.parametrize("name", HEADS)
def test_a_network_learns_the_switches_and_leaves_the_arm_alone(arm_and_data, name):
    arm, data = arm_and_data
    x = training_set(arm, data)
    head = fit(name, x, seed=0, steps=300)
    assert (head.decide(x) == x["closed"]).float().mean() > 0.9
    obs = {"agent_pos": torch.from_numpy(data["state"][10:18])[None], "objects": torch.from_numpy(data["objects"][10:18])[None]}
    action = Policy(arm, head).predict_action({**obs, "gripper_cmd_prev": torch.tensor([0])})["action"]
    arm.gripper_output = "flow"
    torch.testing.assert_close(action[..., 2:], arm.predict_action(dict(obs))["action"][..., 2:])
    assert ((action[..., :2] == 0.0) | (action[..., :2] == torch.tensor(0.04))).all()


def test_an_event_network_switches_once_from_the_last_command(arm_and_data):
    arm, data = arm_and_data
    x = training_set(arm, data)
    head = Head("full_event", x["cond"].shape[1]).eval()
    for last in (0, 1):
        y = {**x, "prev": torch.full_like(x["prev"], last)}
        b = torch.cat([y["prev"][:, None], head.decide(y)], 1)
        assert (b.diff(dim=1).abs().sum(1) <= 1).all()
