"""
State-based study: the same policies, losses and training schedule as the image experiments, but the policy reads object
poses instead of camera images. One run trains and evaluates in minutes on one CPU core, so gripper questions can be
answered with many seeds before spending GPU time on images. Images remain the reported benchmark.

    python scripts/h_a2a/state_study.py collect --task bowl --gripper motion
    python scripts/h_a2a/state_study.py run --task bowl --gripper motion --policy a2a --seed 0 --split dev

`run` trains, then evaluates on the 100 states of the split; policies that output continuous fingers are evaluated twice,
as they are and with the 0.02 threshold (A2A-Th).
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
from task_sim import ROOT, SPECS, action_dict, action_matrix, fingers_open, load_traj, make_env, observe, state_file, trim_still_tail

OUT = ROOT / "eval_outputs" / "state_study"
H, NOBS, T = 8, 8, 16
SETTLE = 10


def rollout(env, spec, init_state, act, max_step):
    """act(q, objects, step) -> (9,) target. Returns per-step arrays."""
    obs, _ = env.reset(states=[init_state])
    log = {k: [] for k in ("q", "obj", "cmd", "chk")}
    closed, run = False, 0
    for t in range(max_step):
        q, o = observe(obs, spec)
        a = act(q, o, t)
        if a is None:
            break
        obs, _, suc, _, _ = env.step(action_dict(a))
        closed |= bool(a[0] < 0.02)
        ok = bool(suc[0]) and closed and (fingers_open(observe(obs, spec)[0]) or not spec.needs_release)
        for k, v in zip(log, (q, o, a, ok)):
            log[k].append(v)
        run = run + 1 if ok else 0
        if run >= SETTLE and act.stop_on_success:
            break
    return {k: np.asarray(v) for k, v in log.items()}


# ---------------------------------------------------------------------------------------- data


def data_path(task, gripper, demos=None):
    """demos: index range other than the task's training demonstrations."""
    return OUT / "data" / f"{task}_{gripper}{'_%d_%d' % tuple(demos) if demos else ''}.npz"


def collect(task, gripper, demos=None):
    from roboverse_learn.il.policies.h_a2a.gripper_commands import command_targets

    spec = SPECS[task]
    env = make_env(spec, camera=False)
    init, actions = load_traj(env, spec.traj)
    keep, info = [], []
    for i in range(*(demos or spec.demos)):
        A = action_matrix(actions[i])
        A[:, :2] = command_targets(A[:, :2], gripper)
        A = trim_still_tail(A)

        def act(q, o, t, A=A):
            return A[min(t, len(A) - 1)] if t < len(A) + 10 else None

        act.stop_on_success = False
        log = rollout(env, spec, init[i], act, len(A) + 10)
        ok = bool(log["chk"][-1])  # success (with an open gripper where the task needs it) still holds at the end
        info.append({"demo": i, "steps": len(A), "success_any": bool(log["chk"].any()), "kept": ok})
        if ok:
            keep.append(log)
    path = data_path(task, gripper, demos)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        state=np.concatenate([k["q"] for k in keep]).astype(np.float32),
        objects=np.concatenate([k["obj"] for k in keep]).astype(np.float32),
        action=np.concatenate([k["cmd"] for k in keep]).astype(np.float32),
        ends=np.cumsum([len(k["q"]) for k in keep]),
        info=json.dumps(info),
    )
    print(f"{task} {gripper}: {len(keep)}/{len(info)} demonstrations kept, {sum(r['success_any'] for r in info)} reached success", flush=True)


def select_episodes(data, keep):
    """Only the episodes where keep is true, in every array of a collected data set."""
    starts = np.r_[0, data["ends"][:-1]]
    rows = np.concatenate([np.arange(s, e) for s, e, k in zip(starts, data["ends"], keep) if k])
    lengths = (data["ends"] - starts)[np.asarray(keep)]
    return {**{k: v[rows] for k, v in data.items() if k in ("state", "objects", "action")}, "ends": np.cumsum(lengths)}


def kept_demos(data):
    return [r["demo"] for r in json.loads(str(data["info"])) if r["kept"]]


def window_rows(ends):
    """(N, 16) buffer rows of every training window: 7 steps of padding on both sides, as RobotImageDataset."""
    rows, start = [], 0
    for end in ends:
        for s in range(start - (NOBS - 1), end - T + (H - 1) + 1):
            rows.append(np.clip(np.arange(s, s + T), start, end - 1))
        start = end
    return np.array(rows)


# ---------------------------------------------------------------------------------------- policy


def make_policy(name, n_obj, overrides=()):
    import hydra
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with initialize_config_dir(config_dir=str(ROOT / "roboverse_learn/il/configs"), version_base=None):
        cfg = compose(
            config_name="default_runner",
            overrides=[f"policy_config={name}", "~shape_meta.obs.head_cam", f"+shape_meta.obs.objects={{shape:[{n_obj}],type:low_dim}}",
                       "policy_config.obs_encoder._target_=roboverse_learn.il.policies.h_a2a.object_encoder.ObjectObsEncoder", *overrides],
        )
    return hydra.utils.instantiate(cfg.policy_config), cfg


def width_overrides(width):
    """All latent and hidden sizes of the arm networks (512 in the image experiments)."""
    ae = "policy_config.action_ae.net"
    return [f"{k}={width}" for k in ("policy_config.latent_dim", "policy_config.flow_net.hidden_dim", f"{ae}.enc_hidden_dim", f"{ae}.dec_hidden_dim", f"{ae}.latent_dim")]


def train(name, data, seed, steps, width=128, lr=1e-3, overrides=()):
    import copy
    import random

    import torch
    from roboverse_learn.il.policies.h_a2a.labels import FINGER_IDX, THRESHOLD
    from roboverse_learn.il.utils.ema_model import EMAModel
    from roboverse_learn.il.utils.lr_scheduler import get_scheduler
    from roboverse_learn.il.utils.normalizer import LinearNormalizer

    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model, cfg = make_policy(name, data["objects"].shape[1], [*width_overrides(width), *overrides])
    norm = LinearNormalizer()
    norm.fit({"action": data["action"], "agent_pos": data["state"], "objects": data["objects"]}, last_n_dims=1, mode="limits")
    model.set_normalizer(norm)
    ema_model = copy.deepcopy(model)
    ema = EMAModel(model=ema_model, update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6, fused=True)
    sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=min(500, steps // 10), num_training_steps=steps)

    rows = window_rows(data["ends"])
    b = (data["action"][:, FINGER_IDX] < THRESHOLD).astype(int)[rows[:, NOBS - 2 : NOBS - 1 + H]]
    switch = (b[:, 1:] != b[:, :1]).any(1)
    rho = cfg.policy_config.get("oversample_rho", None) or 1.0
    p = np.where(switch, float(rho), 1.0)
    p /= p.sum()
    rng = np.random.default_rng(seed)
    tens = {k: torch.from_numpy(data[k]) for k in ("state", "objects", "action")}
    params, ema_params = [q.detach() for q in model.parameters()], list(ema_model.parameters())
    model.train()
    for step in range(steps):
        r = torch.from_numpy(rows[rng.choice(len(rows), 32, p=p)])
        batch = {"obs": {"agent_pos": tens["state"][r], "objects": tens["objects"][r]}, "action": tens["action"][r]}
        loss = model.compute_loss(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        d = ema.get_decay(step)  # EMAModel.step, with one call for all parameters
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, params, 1.0 - d)
    return ema_model.eval(), {"windows": len(rows), "switch_frac": float(switch.mean()), "final_loss": float(loss)}


class ChunkActor:
    """Receding horizon as in the image evaluation: observe every step, predict every 8, execute all 8."""

    stop_on_success = True

    def __init__(self, policy, threshold):
        self.policy, self.threshold = policy, threshold

    def reset(self):
        self.hist, self.cache = [], []
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def __call__(self, q, o, t):
        import torch

        self.hist = (self.hist + [(q, o)])[-NOBS:]
        if not self.cache:
            h = [self.hist[0]] * (NOBS - len(self.hist)) + self.hist
            obs = {
                "agent_pos": torch.from_numpy(np.stack([x[0] for x in h]))[None],
                "objects": torch.from_numpy(np.stack([x[1] for x in h]))[None],
            }
            with torch.no_grad():
                a = self.policy.predict_action(obs)["action"][0].numpy().astype(np.float64)
            if self.threshold:
                a[:, :2] = np.where(a[:, :1] < 0.02, 0.0, 0.04)
            self.cache = list(a)
        return self.cache.pop(0)


def diagnose(log, spec):
    """Failure type of an episode, same definitions as evaluate.py."""
    ok = log["chk"].any()
    c = (log["cmd"][:, 0] < 0.02).astype(int)
    z = log["obj"][:, 2]  # height of the first object = the grasped one
    closes = int((np.diff(np.r_[0, c]) == 1).sum())
    kind = None if ok else "no_close" if closes == 0 else "grasp_miss" if z.max() - z[0] < 0.02 else "after_lift"
    if kind == "after_lift" and c[-1] == 1 and z[-1] - z[0] > 0.01:
        kind = "no_release"
    return {"ok": bool(ok), "stable": bool(len(log["chk"]) >= SETTLE and log["chk"][-SETTLE:].all()), "failure": kind, "closes": closes, "steps": len(c)}


def evaluate(policy, spec, env, init, threshold, max_step):
    actor = ChunkActor(policy, threshold)
    rows = []
    for s in init:
        actor.reset()
        rows.append(diagnose(rollout(env, spec, s, actor, max_step), spec))
    fails = {}
    for r in rows:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    return {
        "episodes": len(rows),
        "success": float(np.mean([r["ok"] for r in rows])),
        "stable": float(np.mean([r["stable"] for r in rows])),
        "failures": fails,
        "closes": float(np.mean([r["closes"] for r in rows])),
        "per_episode": [int(r["ok"]) for r in rows],
    }


def run(a):
    import torch

    torch.set_num_threads(a.threads)
    tag = a.tag or a.policy + (f"_demos{a.demos[1] - a.demos[0]}" if a.demos else "") + (f"_common_{a.common}" if a.common else "")
    out = OUT / a.split / a.task / f"{tag}__{a.gripper}__seed{a.seed}.json"
    if out.exists() and not a.overwrite:
        print("skip", out)
        return
    data = dict(np.load(data_path(a.task, a.gripper, a.demos)))
    if a.common:
        other = set(kept_demos(np.load(data_path(a.task, a.common, a.demos))))
        data = select_episodes(data, [i in other for i in kept_demos(data)])
    if a.max_demos:
        data = select_episodes(data, np.arange(len(data["ends"])) < a.max_demos)
    spec = SPECS[a.task]
    t0 = time.time()
    policy, info = train(a.policy, data, a.seed, a.steps, a.width, a.lr, a.override or ())
    t1 = time.time()
    env = make_env(spec, camera=False)
    path, (i0, i1) = state_file(spec, a.split)
    init, _ = load_traj(env, path)
    init = init[i0:i1][: a.episodes]
    res = {"task": a.task, "gripper": a.gripper, "policy": a.policy, "tag": tag, "seed": a.seed, "split": a.split, "steps": a.steps, "width": a.width, "lr": a.lr,
           "override": a.override, "demos": len(data["ends"]), **info, "train_s": round(t1 - t0, 1)}
    res["raw"] = evaluate(policy, spec, env, init, False, spec.max_step)
    if a.policy.startswith("a2a") and a.policy != "a2a_bce":
        res["th"] = evaluate(policy, spec, env, init, True, spec.max_step)
    res["eval_s"] = round(time.time() - t1, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    show = {k: (v["success"], v["failures"]) for k, v in res.items() if k in ("raw", "th")}
    print(f"{a.task} {tag} {a.gripper} seed{a.seed} demos {res['demos']} train {res['train_s']}s eval {res['eval_s']}s {show}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "run"):
        p = sub.add_parser(name)
        p.add_argument("--task", choices=list(SPECS), required=True)
        p.add_argument("--gripper", choices=["recorded", "threshold", "motion"], default="motion")
        p.add_argument("--demos", type=int, nargs=2, help="index range (default: the task's training demonstrations)")
        if name == "run":
            p.add_argument("--policy", required=True, help="a policy_config name, e.g. a2a, h_a2a, h_a2a_v2b")
            p.add_argument("--tag", help="name of the variant in the output file (default: the policy)")
            p.add_argument("--override", action="append", help="hydra override, e.g. policy_config.prev_flip_prob=0.3")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--split", choices=["dev", "test", "demos"], default="dev", help="demos: the initial states seen in training")
            p.add_argument("--steps", type=int, default=7500, help="optimizer steps (30 epochs x 250)")
            p.add_argument("--width", type=int, default=128, help="latent and hidden size of the arm networks")
            p.add_argument("--lr", type=float, default=1e-3, help="the image runs use 1e-4 for networks four times as wide")
            p.add_argument("--episodes", type=int, default=100)
            p.add_argument("--max_demos", type=int, default=0)
            p.add_argument("--common", choices=["recorded", "threshold", "motion"], help="train only on demonstrations that this other version of the commands also kept")
            p.add_argument("--threads", type=int, default=1)
            p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    collect(a.task, a.gripper, a.demos) if a.cmd == "collect" else run(a)
    sys.stdout.flush()
    os._exit(0)  # metasim handlers can hang on close


if __name__ == "__main__":
    main()
