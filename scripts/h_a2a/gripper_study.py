"""
Which gripper network should sit on top of A2A? Several small networks on the same finished arm, without images.

    python scripts/h_a2a/state_study.py run --task bowl --gripper recorded --common motion --policy h_a2a_v5 --seed 0
    python scripts/h_a2a/gripper_study.py --task bowl --gripper recorded --common motion --seed 0 --heads full scene full_event

The second command takes the arm that the first one trained and keeps it frozen. For every name in --heads it fits a new gripper
network on the training windows (1,000 steps of batch 256, about half a minute) and rolls it out on the dev states. The arm is the
same in all of them, so differences come from the gripper network. A name is what the network sees, plus "_event" for the question:

    full     the scene and the 8 steps that A2A proposes, arm and fingers
    scene    the scene and the arm part of the proposal
    path     the arm part of the proposal only

    without  "open or closed at this step?", for every step, as in H-A2A v5
    _event   "in how many steps is the next switch?", as in the first H-A2A; also reads the last command, which this question needs

Results: eval_outputs/state_study/<split>/<task>/heads__<name of the run>.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import state_study as study
import torch
import torch.nn.functional as F
from task_sim import SPECS, load_traj, make_env, state_file

from roboverse_learn.il.policies.h_a2a.h_a2a_v5_policy import GripperHead
from roboverse_learn.il.policies.h_a2a.labels import binarize, decode_events, event_decision, event_labels, finger_targets

H, NOBS = study.H, study.NOBS
FINGERS, ARM = [0, 1], list(range(2, 9))
HEADS = [f"{sees}{question}" for sees in ("full", "scene", "path") for question in ("", "_event")]


class Head(torch.nn.Module):
    """GripperHead of H-A2A v5 for one of the names above -> logits (B, 8), or (B, 9) with "no switch" first."""

    def __init__(self, name, scene_dim):
        super().__init__()
        sees, _, question = name.partition("_")
        self.event = question == "event"
        self.dims = FINGERS + ARM if sees == "full" else ARM
        self.net = GripperHead(len(self.dims), 0 if sees == "path" else scene_dim, len(FINGERS) + self.event, NOBS)

    def forward(self, x):
        fingers = x["fingers"]
        if self.event:
            fingers = torch.cat([fingers, x["prev"][:, None, None].expand(-1, NOBS, 1).float()], dim=-1)
        logits = self.net(x["path"][..., self.dims], x["now"][..., self.dims], fingers, x["cond"])
        return F.pad(logits, (1, 0)) if self.event else logits  # softmax only sees differences, so "no switch" can stay at 0

    def loss(self, x):
        if self.event:
            return F.cross_entropy(self(x), x["k"])
        return F.binary_cross_entropy_with_logits(self(x), x["closed"].float())

    def decide(self, x):
        """(B, 8) commands, 1 = closed."""
        logits = self(x)
        return decode_events(event_decision(logits, rho=1.0), x["prev"]) if self.event else (logits > 0).long()


@torch.no_grad()
def inputs(policy, obs, prev):
    """What a gripper network can read: A2A's proposal (normalized), the joints now, the finger history, the scene, the last command."""
    nobs = policy.normalizer.normalize(obs)
    z0, cond = policy._encode(nobs)
    path = policy.action_decoder(policy._generate(z0, cond))
    now = policy.normalizer["action"].normalize(obs["agent_pos"][:, NOBS - 1])
    return {"path": path, "now": now, "fingers": nobs["agent_pos"][:, :NOBS][..., FINGERS], "cond": cond, "prev": prev}


def training_set(policy, data):
    """inputs() and labels of every training window."""
    rows = torch.from_numpy(study.window_rows(data["ends"]))
    state, objects, action = (torch.from_numpy(data[k]) for k in ("state", "objects", "action"))
    parts = []
    for r in rows.split(512):
        k, prev = event_labels(action[r])
        x = inputs(policy, {"agent_pos": state[r[:, :NOBS]], "objects": objects[r[:, :NOBS]]}, prev)
        parts.append({**x, "k": k, "closed": binarize(action[r[:, NOBS - 1 : NOBS - 1 + H]][..., 0])})
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def fit(name, x, seed, steps=1000):
    torch.manual_seed(seed)
    head = Head(name, x["cond"].shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(len(x["k"]), (256,))
        loss = head.loss({k: v[i] for k, v in x.items()})
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return head.eval()


class Policy:
    """The frozen arm with one gripper network, for state_study.evaluate."""

    _get_b_prev = None  # its presence makes ChunkActor pass the last executed command

    def __init__(self, arm, head):
        self.arm, self.head = arm, head

    def predict_action(self, obs):
        obs = dict(obs)
        x = inputs(self.arm, obs, obs.pop("gripper_cmd_prev"))
        action = self.arm.normalizer["action"].unnormalize(x["path"]).float()
        action[..., FINGERS] = finger_targets(self.head.decide(x)).to(action)
        return {"action": action}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(SPECS), required=True)
    ap.add_argument("--gripper", choices=["recorded", "threshold", "motion"], default="motion")
    ap.add_argument("--common", choices=["recorded", "threshold", "motion"])
    ap.add_argument("--seed", type=int, default=0, help="seed of the finished run, also used for the gripper networks")
    ap.add_argument("--heads", nargs="+", choices=HEADS, default=["full", "scene", "full_event"])
    ap.add_argument("--split", choices=["dev", "test", "demos"], default="dev")
    ap.add_argument("--episodes", type=int, default=100)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)

    name = "h_a2a_v5" + (f"_common_{a.common}" if a.common else "") + f"__{a.gripper}__seed{a.seed}"
    data = dict(np.load(study.data_path(a.task, a.gripper)))
    if a.common:
        other = set(study.kept_demos(np.load(study.data_path(a.task, a.common))))
        data = study.select_episodes(data, [i in other for i in study.kept_demos(data)])
    arm, _ = study.make_policy("h_a2a_v5", data["objects"].shape[1], study.width_overrides(128))
    arm.load_state_dict(torch.load(study.OUT / "ckpt" / a.task / f"{name}.pt", map_location="cpu"), strict=False)  # its gripper networks are not used
    x = training_set(arm.eval(), data)

    spec = SPECS[a.task]
    env = make_env(spec, camera=False)
    path, (i0, i1) = state_file(spec, a.split)
    init, _ = load_traj(env, path)
    out = study.OUT / a.split / a.task / f"heads__{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    for h in a.heads:
        if h in res:
            continue
        t0 = time.time()
        res[h] = study.evaluate(Policy(arm, fit(h, x, a.seed)), spec, env, init[i0:i1][: a.episodes], False, spec.max_step)
        out.write_text(json.dumps(res))
        print(f"{a.task} {name} {h}: {res[h]['success']:.2f} {res[h]['failures']} closes {res[h]['closes']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    os._exit(0)  # metasim handlers can hang on close


if __name__ == "__main__":
    main()
