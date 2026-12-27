"""
State-based study: the same policies, losses and training schedule as the image experiments, but the policy reads object
poses instead of camera images. One run trains and evaluates in minutes on one CPU core, so gripper questions can be
answered with many seeds before spending GPU time on images. Images remain the reported benchmark.

    python scripts/h_a2a/state_study.py collect --task bowl --gripper motion
    python scripts/h_a2a/state_study.py run --task bowl --gripper motion --policy a2a --seed 0 --split dev

With --lost, both commands use the version of the data that stores finger positions instead of gripper commands (collect_task.py). `run`
with --commands then teaches the commands read from the finger motion to the whole policy (h_a2a_v5_commands of run_task.py).
`run` trains, then evaluates on the 100 states of the split; policies that output continuous fingers are evaluated twice,
as they are and with the 0.02 threshold (A2A-Th). The trained weights stay in eval_outputs/state_study/ckpt, so the same
command with other --execute values only adds evaluations.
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
from demo_augment import Augment, episodes, finger_positions
from task_sim import ROOT, SPECS, action_dict, fingers_open, load_traj, make_env, observe, state_file

from roboverse_learn.il.policies.h_a2a.gripper_commands import with_commands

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


def data_path(task, gripper, demos=None, variant=None, lost=False):
    """demos: index range other than the task's training demonstrations. variant: name of a set with disturbed replays."""
    return OUT / "data" / f"{task}_{gripper}{'_%d_%d' % tuple(demos) if demos else ''}{'_lost' if lost else ''}{'_' + variant if variant else ''}.npz"


def replay(env, spec, init_state, labels, executed):
    """Run the executed commands and hold the last one for 10 steps. The log's cmd holds the labels, "executed" what was sent."""
    n = len(executed) + 10
    labels, executed = (np.concatenate([x, np.repeat(x[-1:], 10, 0)]) for x in (labels, executed))

    def act(q, o, t):
        return executed[t]

    act.stop_on_success = False
    log = rollout(env, spec, init_state, act, n)
    return {**log, "executed": log["cmd"], "cmd": labels}


def replay_demos(job):
    """One worker of collect: (task, gripper, demo numbers, Augment, lost) -> [(row, log or None)]."""
    task, gripper, numbers, augment, lost = job
    spec = SPECS[task]
    env = make_env(spec, camera=False)
    init, actions = load_traj(env, spec.traj)

    def record(state, labels, executed):
        log = replay(env, spec, state, labels, executed)
        if lost and spec.has_commands:
            log["cmd"][:, :2] = finger_positions(log["q"])
        return log, log["chk"][-1]  # success (with an open gripper where the task needs it) still holds at the end

    return list(episodes(env, spec, init, actions, numbers, gripper, augment, record, lost=lost and not spec.has_commands))


def collect(task, gripper, demos=None, variant=None, augment=Augment(), jobs=1, lost=False):
    import multiprocessing as mp

    numbers = list(range(*(demos or SPECS[task].demos)))
    parts = [(task, gripper, numbers[w::jobs], augment, lost) for w in range(jobs)]
    if jobs > 1:
        with mp.get_context("spawn").Pool(jobs) as pool:
            results = [r for part in pool.map(replay_demos, parts) for r in part]
    else:
        results = replay_demos(parts[0])
    results.sort(key=lambda r: (r[0]["copy"], r[0]["demo"], r[0]["trial"]))
    info, keep = [r[0] for r in results], [r[1] for r in results if r[1] is not None]
    path = data_path(task, gripper, demos, variant, lost)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        state=np.concatenate([k["q"] for k in keep]).astype(np.float32),
        objects=np.concatenate([k["obj"] for k in keep]).astype(np.float32),
        action=np.concatenate([k["cmd"] for k in keep]).astype(np.float32),
        executed=np.concatenate([k["executed"] for k in keep]).astype(np.float32),
        ends=np.cumsum([len(k["q"]) for k in keep]),
        info=json.dumps(info),
    )
    clean, new = [r["kept"] for r in info if r["copy"] == 0], [r["kept"] for r in info if r["copy"]]
    print(f"{task} {gripper}: {sum(clean)}/{len(clean)} demonstrations kept", flush=True)
    if new:
        print(f"new episodes ({augment}): {sum(new)} kept of {len(new)} tried", flush=True)


def select_episodes(data, keep):
    """Only the episodes where keep is true, in every array of a collected data set."""
    starts = np.r_[0, data["ends"][:-1]]
    rows = np.concatenate([np.arange(s, e) for s, e, k in zip(starts, data["ends"], keep) if k])
    lengths = (data["ends"] - starts)[np.asarray(keep)]
    return {**{k: v[rows] for k, v in data.items() if k in ("state", "objects", "action", "executed")}, "ends": np.cumsum(lengths)}


def kept_demos(data):
    """Demonstration number of every episode in a collected data set."""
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
    from roboverse_learn.il.policies.h_a2a.gripper_commands import episode_commands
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
    closed = torch.from_numpy(episode_commands(data["action"][:, :2], data["ends"]))
    executed = torch.from_numpy((data["executed"][:, FINGER_IDX] < THRESHOLD).astype(np.int64)) if "executed" in data else None
    params, ema_params = [q.detach() for q in model.parameters()], list(ema_model.parameters())
    model.train()
    for step in range(steps):
        r = torch.from_numpy(rows[rng.choice(len(rows), 32, p=p)])
        batch = {"obs": {"agent_pos": tens["state"][r], "objects": tens["objects"][r]}, "action": tens["action"][r], "gripper_closed": closed[r]}
        if executed is not None:  # in a disturbed replay the last executed command can differ from the label
            batch["gripper_cmd_prev"] = executed[r[:, NOBS - 2]]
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
    """
    Observe every step, predict 8 actions, execute the first `execute` of them (8 = as in the image evaluation), predict again.
    cut_at_switch: stop a chunk just before a predicted gripper switch, so that a switch is always decided on a fresh observation.
    fingers: what happens to the predicted finger targets. None = executed as they are, "th" = the 0.02 m rule (A2A-Th), "motion" = the
    motion rule of gripper_commands.py, which closes and opens the hand when the predicted targets start to move (A2A-M).
    """

    stop_on_success = True

    def __init__(self, policy, fingers=None, execute=H, cut_at_switch=False):
        from roboverse_learn.il.policies.h_a2a.gripper_commands import MotionRule

        assert fingers in (None, "th", "motion") and not (fingers == "motion" and cut_at_switch), (fingers, cut_at_switch)
        self.policy, self.threshold, self.execute, self.cut = policy, fingers == "th", execute, cut_at_switch
        self.rule = MotionRule() if fingers == "motion" else None
        self.wants_prev = hasattr(policy, "_get_b_prev")  # event heads need the last command that was really executed

    def reset(self):
        self.hist, self.cache, self.last = [], [], 0.04
        if self.rule:
            self.rule.reset()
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
            if self.wants_prev:
                obs["gripper_cmd_prev"] = torch.tensor([int(self.last < 0.02)])
            with torch.no_grad():
                a = self.policy.predict_action(obs)["action"][0].numpy().astype(np.float64)
            if self.threshold:
                a[:, :2] = np.where(a[:, :1] < 0.02, 0.0, 0.04)
            n = self.execute
            if self.cut:
                switch = np.flatnonzero((a[:, 0] < 0.02) != (self.last < 0.02))
                if len(switch) and switch[0] > 0:
                    n = min(n, int(switch[0]))
            self.cache = list(a[:n])
        a = self.cache.pop(0)
        if self.rule:
            a[:2] = 0.0 if self.rule(np.abs(a[:2]).mean()) else 0.04
        self.last = a[0]
        return a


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


def evaluate(policy, spec, env, init, fingers, max_step, log_file=None, **execution):
    actor = ChunkActor(policy, fingers, **execution)
    rows, logs = [], []
    for s in init:
        actor.reset()
        logs.append(rollout(env, spec, s, actor, max_step))
        rows.append(diagnose(logs[-1], spec))
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(log_file, ends=np.cumsum([len(x["q"]) for x in logs]), **{k: np.concatenate([x[k] for x in logs]).astype(np.float32) for k in logs[0]})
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


def load_policy(name, path, n_obj, width, overrides):
    import torch

    policy, _ = make_policy(name, n_obj, [*width_overrides(width), *overrides])
    policy.load_state_dict(torch.load(path, map_location="cpu"))
    return policy.eval()


def mode_name(fingers, execute, cut, gripper=None):
    return (fingers or gripper or "raw") + (f"@{execute}" if execute != H else "") + ("_cut" if cut else "")


def run(a):
    import torch

    torch.set_num_threads(a.threads)
    tag = a.tag or a.policy + (f"_demos{a.demos[1] - a.demos[0]}" if a.demos else "") + (f"_common_{a.common}" if a.common else "") + (f"_{a.variant}" if a.variant else "") + "_lost" * a.lost + "_commands" * a.commands
    name = f"{tag}__{a.gripper}__seed{a.seed}"
    out, ckpt = OUT / a.split / a.task / f"{name}.json", OUT / "ckpt" / a.task / f"{name}.pt"
    continuous = a.policy.startswith("a2a") and a.policy != "a2a_bce"
    grippers = [(None, None)] + [("th", None), ("motion", None)] * continuous  # (fingers of ChunkActor, gripper_output)
    if a.policy.startswith("h_a2a_v5"):  # one checkpoint, three gripper networks, A2A ("flow"), A2A-Th ("th") and A2A-M ("motion")
        grippers = [(None, "full"), (None, "scene"), (None, "path"), (None, "flow"), ("th", "flow"), ("motion", "flow")]
    modes = [(f, n, cut, g) for n in a.execute for cut in ([False, True] if a.cut else [False]) for f, g in grippers if not (f and a.no_th) and not (f == "motion" and cut)]
    res = json.loads(out.read_text()) if out.exists() and not a.overwrite else {}
    modes = [m for m in modes if mode_name(*m) not in res]
    if not modes:
        print("skip", out)
        return
    data = dict(np.load(data_path(a.task, a.gripper, a.demos, a.variant, a.lost)))
    if a.common:
        other = set(kept_demos(np.load(data_path(a.task, a.common, a.demos))))
        data = select_episodes(data, [i in other for i in kept_demos(data)])
    if a.max_demos:
        data = select_episodes(data, np.arange(len(data["ends"])) < a.max_demos)
    if a.commands:
        data["action"] = with_commands(data["action"], data["ends"])
    if a.lost or a.commands:
        data["executed"] = data["action"]  # what the training can know about the last command, as in the image experiments
    spec = SPECS[a.task]
    if ckpt.exists() and not a.overwrite:
        policy = load_policy(a.policy, ckpt, data["objects"].shape[1], a.width, a.override or ())
    else:
        t0 = time.time()
        policy, info = train(a.policy, data, a.seed, a.steps, a.width, a.lr, a.override or ())
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(policy.state_dict(), ckpt)
        res = {"task": a.task, "gripper": a.gripper, "policy": a.policy, "tag": tag, "seed": a.seed, "split": a.split, "steps": a.steps, "width": a.width,
               "lr": a.lr, "override": a.override, "demos": len(data["ends"]), **info, "train_s": round(time.time() - t0, 1), **res}
    env = make_env(spec, camera=False)
    path, (i0, i1) = state_file(spec, a.split)
    init, _ = load_traj(env, path)
    init = init[i0:i1][: a.episodes]
    out.parent.mkdir(parents=True, exist_ok=True)
    for m in modes:
        t1 = time.time()
        log_file = OUT / "logs" / a.split / a.task / f"{name}__{mode_name(*m)}.npz"
        if m[3]:
            policy.gripper_output = m[3]
        r = evaluate(policy, spec, env, init, m[0], spec.max_step, log_file, execute=m[1], cut_at_switch=m[2])
        res[mode_name(*m)] = {**r, "eval_s": round(time.time() - t1, 1)}
        out.write_text(json.dumps(res))
        print(f"{a.task} {tag} {a.gripper} seed{a.seed} {mode_name(*m)}: {r['success']:.2f} {r['failures']} closes {r['closes']:.2f} ({time.time() - t1:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "run"):
        p = sub.add_parser(name)
        p.add_argument("--task", choices=list(SPECS), required=True)
        p.add_argument("--gripper", choices=["recorded", "threshold", "motion"], default="motion")
        p.add_argument("--demos", type=int, nargs=2, help="index range (default: the task's training demonstrations)")
        p.add_argument("--variant", help="name of a data set with additional episodes (demo_augment.py)")
        p.add_argument("--lost", action="store_true", help="the version of the data with finger positions instead of gripper commands (collect_task.py)")
        if name == "collect":
            p.add_argument("--copies", type=int, default=0, help="new episodes per demonstration")
            p.add_argument("--move", action="store_true", help="new object positions and arm starts")
            p.add_argument("--arm_std", type=float, default=0.0, help="disturbance of the executed arm targets in rad")
            p.add_argument("--max_delay", type=int, default=0, help="gripper switches come up to this many steps late")
            p.add_argument("--jobs", type=int, default=1)
        else:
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
            p.add_argument("--commands", action="store_true", help="the arm too learns the commands that the finger motion shows (h_a2a_v5_commands)")
            p.add_argument("--execute", type=int, nargs="+", default=[H], help="how many of the 8 predicted actions to execute before predicting again")
            p.add_argument("--cut", action="store_true", help="also evaluate with chunks that end just before a predicted gripper switch")
            p.add_argument("--no_th", action="store_true", help="skip the evaluations with the 0.02 threshold and with the motion rule")
            p.add_argument("--threads", type=int, default=1)
            p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "collect":
        collect(a.task, a.gripper, a.demos, a.variant, Augment(a.copies, a.move, a.arm_std, a.max_delay), a.jobs, a.lost)
    else:
        run(a)
    sys.stdout.flush()
    os._exit(0)  # metasim handlers can hang on close


if __name__ == "__main__":
    main()
