"""
Closed-loop evaluation for H-A2A and the baselines (proposal, evaluation protocol).

One run = one checkpoint x one set of initial states. Differences from the released evaluate():
  * success is release-aware: the released checker holds AND the gripper was commanded closed at least once
    AND both measured fingers are open (>= 0.015). The rollout does NOT stop at the first checker success;
    it stops once release-aware success has held for --settle_steps consecutive steps, or at --max_step.
  * initial states come from --states heldout (100 new states, make_heldout_states.py) or seen (the 50 task states)
  * every step is logged (commanded action, measured joints, bowl/plate/gripper positions, checker, timings)
  * camera renders rgb only (the released one also renders depth, which the policy never reads), video is optional
  * --gripper_threshold turns A2A into A2A-Th: predicted finger targets < 0.02 -> 0.0 (closed), else 0.04 (open)

Outputs in --out:
  config.json           arguments, checkpoint cfg summary, robot body names used
  episodes.jsonl        one line of metrics per episode (resumable: finished episodes are skipped)
  episodes/0007.npz     per-step arrays of episode 7
  summary.json          rates and averages over all finished episodes
  videos/0007.mp4       only with --video_every N

    python scripts/h_a2a/evaluate.py --ckpt il_outputs/tier1/bowl/h_a2a/seed0/checkpoints/30.ckpt \
        --states heldout --out eval_outputs/tier1/bowl/h_a2a/seed0/heldout
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

TASK = "libero_90.kitchen_scene1_put_the_black_bowl_on_the_plate"
TRAJ_DIR = "roboverse_data/trajs/libero90"
STATE_FILES = {
    "seen": f"{TRAJ_DIR}/libero_90_kitchen_scene1_put_the_black_bowl_on_the_plate_traj_v2.pkl",
    "heldout": f"{TRAJ_DIR}/libero_90_kitchen_scene1_put_the_black_bowl_on_the_plate_traj_heldout100_v2.pkl",
}
BOWL, PLATE, ROBOT = "akita_black_bowl", "plate", "franka"
FINGER_THRESHOLD = 0.02  # b_t = 1 (closed) when the commanded finger target is below this
OPEN_VALUE, CLOSED_VALUE = 0.04, 0.0
OPEN_MEASURED = 0.015  # release-aware success: both measured fingers at least this open
LIFT_HEIGHT = 0.02  # bowl counts as lifted when it rose this much above its start height
PLACE_XY, PLACE_DZ = 0.06, 0.03  # the task checker's region (for diagnostics only; the checker itself is env.step's)


# --------------------------------------------------------------------------------------------------
# pure functions (tested without a simulator in tests/test_evaluate.py)
# --------------------------------------------------------------------------------------------------

def threshold_gripper(action_dict_list, joint_names_sorted):
    """A2A-Th: snap both finger targets to closed (0.0) or open (0.04), decided by the first finger
    (the same finger that defines b_t in the labels), so the two fingers never disagree."""
    fingers = [jn for jn in joint_names_sorted if "finger" in jn]
    for d in action_dict_list:
        tgt = d[ROBOT]["dof_pos_target"]
        v = CLOSED_VALUE if tgt[fingers[0]] < FINGER_THRESHOLD else OPEN_VALUE
        for jn in fingers:
            tgt[jn] = v
    return action_dict_list


def motion_gripper(action_dict_list, joint_names_sorted, rule):
    """A2A-M: close and open the hand when the predicted finger targets start to move (rule: gripper_commands.MotionRule), one environment."""
    fingers = [jn for jn in joint_names_sorted if "finger" in jn]
    (d,) = action_dict_list
    tgt = d[ROBOT]["dof_pos_target"]
    v = CLOSED_VALUE if rule(np.mean([abs(float(tgt[jn])) for jn in fingers])) else OPEN_VALUE
    for jn in fingers:
        tgt[jn] = v
    return action_dict_list


def release_aware(checker: bool, closed_once: bool, fingers_measured) -> bool:
    return bool(checker and closed_once and np.all(np.abs(np.asarray(fingers_measured)) >= OPEN_MEASURED))


def episode_metrics(log: dict, finger_cols, settle_steps: int) -> dict:
    """Per-episode metrics from the per-step arrays (all arrays have length T)."""
    cmd = log["cmd"]  # (T, 9) commanded joint targets, RoboVerse sorted order
    qpos = log["qpos"]  # (T, 9) measured joint positions before the action
    bowl, plate, grip = log["bowl"], log["plate"], log["grip"]  # (T, 3)
    checker, ra = log["checker"].astype(bool), log["release_aware"].astype(bool)
    T = len(cmd)
    b = (cmd[:, finger_cols[0]] < FINGER_THRESHOLD).astype(np.int8)  # commanded closed?
    switches = np.flatnonzero(np.diff(b) != 0) + 1  # step where the command changes
    closes = sorted([int(s) for s in switches if b[s] == 1] + ([0] if T and b[0] == 1 else []))
    opens = [int(s) for s in switches if b[s] == 0]
    first_close = closes[0] if closes else None
    first_release = next((s for s in opens if first_close is not None and s > first_close), None)

    z0 = float(bowl[0, 2]) if T else 0.0
    lift = bowl[:, 2] - z0 if T else np.zeros(0)
    lifted = bool(T and lift.max() > LIFT_HEIGHT)
    xy = np.linalg.norm(bowl[:, :2] - plate[:, :2], axis=1) if T else np.zeros(0)

    success_any = bool(ra.any())
    first_success = int(np.argmax(ra)) if success_any else None
    run, best = 0, 0
    for v in ra:
        run = run + 1 if v else 0
        best = max(best, run)

    if success_any:
        failure = None
    elif first_close is None:
        failure = "no_close"  # never tried to grasp (approach failure)
    elif not lifted:
        failure = "grasp_miss"  # closed but the bowl never left the table
    elif not checker.any():
        failure = "transport"  # bowl lifted but never got onto the plate (incl. drops)
    else:
        failure = "release"  # bowl was on the plate but the gripper never ended open there
    m = {
        "steps": T,
        "success_release_aware": success_any,
        "success_stable": bool(best >= settle_steps),
        "success_checker_once": bool(checker.any()),  # released metric (stops at first checker success)
        "success_checker_end": bool(checker[-1]) if T else False,
        "first_success_step": first_success,
        "first_checker_step": int(np.argmax(checker)) if checker.any() else None,
        "failure": failure,
        "n_close_cmd": len(closes),
        "n_open_cmd": len(opens),
        "n_gripper_switches": int(len(switches) + (1 if T and b[0] == 1 else 0)),
        "first_close_step": first_close,
        "first_release_step": first_release,
        "grip_bowl_dist_at_close": float(np.linalg.norm(grip[first_close] - bowl[first_close])) if first_close is not None else None,
        "bowl_lifted": lifted,
        "bowl_max_lift": float(lift.max()) if T else 0.0,
        "bowl_plate_xy_at_release": float(xy[first_release]) if first_release is not None else None,
        "bowl_plate_dz_at_release": float(bowl[first_release, 2] - plate[first_release, 2]) if first_release is not None else None,
        "dropped": bool(lifted and first_release is None and not checker.any() and lift[-1] < 0.005),
        "policy_ms_mean": float(np.mean(log["policy_ms"])) if T else 0.0,
        "policy_ms_replan_mean": float(np.mean(log["policy_ms"][log["replan"].astype(bool)])) if T and log["replan"].any() else 0.0,
        "sim_ms_mean": float(np.mean(log["sim_ms"])) if T else 0.0,
    }
    return m


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"episodes": 0}
    rate = lambda k: float(np.mean([bool(r[k]) for r in rows]))  # noqa: E731
    mean = lambda k: float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None  # noqa: E731
    fails = {}
    for r in rows:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    return {
        "episodes": n,
        "success_release_aware": rate("success_release_aware"),
        "success_stable": rate("success_stable"),
        "success_checker_once": rate("success_checker_once"),
        "success_checker_end": rate("success_checker_end"),
        "failures": fails,
        "mean_gripper_switches": mean("n_gripper_switches"),
        "episodes_with_regrasp": int(sum(r["n_close_cmd"] > 1 for r in rows)),
        "mean_first_close_step": mean("first_close_step"),
        "mean_grip_bowl_dist_at_close": mean("grip_bowl_dist_at_close"),
        "mean_bowl_plate_xy_at_release": mean("bowl_plate_xy_at_release"),
        "policy_ms_mean": mean("policy_ms_mean"),
        "policy_ms_replan_mean": mean("policy_ms_replan_mean"),
        "sim_ms_mean": mean("sim_ms_mean"),
    }


# --------------------------------------------------------------------------------------------------
# simulator side
# --------------------------------------------------------------------------------------------------

def load_policy_runner(ckpt_path, scenario, device, out_dir, task=TASK):
    import dill
    import torch
    from omegaconf import OmegaConf

    from roboverse_learn.il.runners.default_eval_runner import DefaultEvalRunner
    from roboverse_learn.il.runners.default_runner import DefaultRunner

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    payload = torch.load(open(ckpt_path, "rb"), pickle_module=dill, map_location="cpu")
    cfg = copy.deepcopy(payload["cfg"])
    OmegaConf.set_struct(cfg, False)
    # the training runs were started with eval_enable=False, so their stored eval_config still has the
    # repo default (end-effector control). The policies act in joint space: set it like smoke_test.sh did.
    cfg.eval_config.policy_runner.obs.obs_type = "joint_pos"
    cfg.eval_config.policy_runner.action.action_type = "joint_pos"
    cfg.eval_config.policy_runner.action.delta = 0
    cfg.eval_config.eval_args.task = task
    cfg.eval_config.eval_args.sim = "mujoco"
    payload["cfg"] = cfg

    class _EvalRunner(DefaultEvalRunner):
        def _init_policy(self, default_runner, **kwargs):  # same as DefaultEvalRunner, without reloading the file
            from collections import deque

            from roboverse_learn.il.configs.base_config import DiffusionPolicyCfg

            self.task_name = task
            default_runner.load_payload(payload, exclude_keys=("optimizer",), include_keys=None)
            policy = default_runner.ema_model if cfg.train_config.training_params.use_ema else default_runner.model
            policy.to(torch.device(self.device)).eval()
            self.policy, self.yaml_cfg = policy, cfg
            self.policy_cfg = DiffusionPolicyCfg()
            self.policy_cfg.obs_config.from_dict(OmegaConf.to_container(cfg.eval_config.policy_runner.obs))
            self.policy_cfg.action_config.from_dict(OmegaConf.to_container(cfg.eval_config.policy_runner.action))
            self.policy_cfg.action_config.action_chunk_steps = getattr(policy, "n_action_steps", cfg.n_action_steps)
            self.policy_cfg.obs_config.obs_dim = cfg.shape_meta.obs.agent_pos.shape[0]
            self.policy_cfg.action_config.action_dim = cfg.shape_meta.action.shape[0]
            self.obs = deque(maxlen=getattr(policy, "n_obs_steps", cfg.n_obs_steps) + 1)
            self.env = None

    runner = DefaultRunner(cfg, output_dir=str(out_dir))
    runner.optimizer = None  # never needed here
    eval_runner = _EvalRunner(runner, scenario=scenario, num_envs=1, checkpoint_path=ckpt_path, device=device, task_name=task)
    info = {
        "policy_target": cfg.policy_config._target_,
        "policy_name": str(cfg.get("policy_name", "")),
        "seed": int(cfg.train_config.training_params.seed),
        "use_ema": bool(cfg.train_config.training_params.use_ema),
        "n_obs_steps": int(cfg.n_obs_steps),
        "n_action_steps": int(eval_runner.policy_cfg.action_config.action_chunk_steps),
        "gripper_head": str(cfg.policy_config.get("gripper_head", "")) or None,
        "oversample_rho": cfg.policy_config.get("oversample_rho", None),
    }
    del payload
    return eval_runner, info


def make_env(device):
    from metasim.scenario.cameras import PinholeCameraCfg
    from metasim.scenario.lights import DiskLightCfg, SphereLightCfg
    from metasim.task.registry import get_task_class

    task_cls = get_task_class(TASK)
    camera = PinholeCameraCfg(name="camera0", data_types=["rgb"], width=256, height=256, pos=(2.0, 0.0, 2), look_at=(0.0, 0.0, 0.0))
    lights = [  # identical to the released evaluate() (raytracing intensities)
        DiskLightCfg(name="ceiling_main", intensity=12000.0, color=(1.0, 1.0, 1.0), radius=1.2, pos=(0.0, 0.0, 2.8), rot=(0.7071, 0.0, 0.0, 0.7071)),
        SphereLightCfg(name="ceiling_ne", intensity=5000.0, color=(1.0, 1.0, 1.0), radius=0.6, pos=(1.0, 1.0, 2.5)),
        SphereLightCfg(name="ceiling_nw", intensity=5000.0, color=(1.0, 1.0, 1.0), radius=0.6, pos=(-1.0, 1.0, 2.5)),
        SphereLightCfg(name="ceiling_sw", intensity=5000.0, color=(1.0, 1.0, 1.0), radius=0.6, pos=(-1.0, -1.0, 2.5)),
        SphereLightCfg(name="ceiling_se", intensity=5000.0, color=(1.0, 1.0, 1.0), radius=0.6, pos=(1.0, -1.0, 2.5)),
    ]
    scenario = task_cls.scenario.update(robots=[ROBOT], simulator="mujoco", num_envs=1, headless=True, lights=lights, cameras=[camera])
    env = task_cls(scenario, device=device)
    return env, scenario


def grip_point_fn(body_names):
    """Index rule for the gripper position: midpoint of the two finger bodies, else the hand body."""
    names = list(body_names)
    fingers = [i for i, n in enumerate(names) if "finger" in n.lower()]
    hand = [i for i, n in enumerate(names) if "hand" in n.lower()]
    if len(fingers) >= 2:
        idx, label = fingers[:2], "finger midpoint: " + ", ".join(names[i] for i in fingers[:2])
    elif hand:
        idx, label = hand[:1], f"hand: {names[hand[0]]}"
    else:
        idx, label = [len(names) - 1], f"last body: {names[-1]}"
    return (lambda body_state: body_state[0, idx, :3].mean(0).cpu().numpy()), label


def run_episode(env, policy_runner, init_state, joint_names, finger_cols, args, want_video, grasped=BOWL, target=PLATE, needs_release=True, poses=(), arm_path=None, right_fingers=None):
    """
    grasped / target: object names logged as "bowl" / "plate" (other tasks reuse the same metrics).
    poses: names of objects whose position and orientation (w, x, y, z) are also logged at every step, (T, objects, 7).
    arm_path: (T, joints) targets for the arm instead of the policy's, the policy moves only the fingers (hand_or_arm.py).
    right_fingers: (joints, position of the grasped object) -> finger target, instead of the policy's, which moves only the arm (hand_or_arm.py).
    """
    import torch

    from roboverse_learn.il.policies.h_a2a.gripper_commands import MotionRule

    rule = MotionRule() if getattr(args, "gripper_motion", False) else None
    sync = torch.cuda.synchronize if (torch.cuda.is_available() and "cuda" in args.device) else (lambda: None)
    obs, _ = env.reset(states=[init_state])
    policy_runner.reset()
    grip_fn = args._grip_fn
    T = args.max_step
    log = {k: [] for k in ("cmd", "qpos", "bowl", "plate", "grip", "checker", "release_aware", "policy_ms", "sim_ms", "replan", *(["poses"] if poses else []))}
    frames = []
    closed_once, run = False, 0
    for step in range(T):
        rs = obs.robots[ROBOT]
        qpos = rs.joint_pos[0].cpu().numpy().astype(np.float32)
        if want_video:
            frames.append(np.asarray(obs.cameras["camera0"].rgb[0].cpu()))
        replan = len(policy_runner.action_cache) == 0
        t0 = time.perf_counter()
        action = policy_runner.get_action({"rgb": obs.cameras["camera0"].rgb, "joint_qpos": rs.joint_pos})
        if args.gripper_threshold:
            action = threshold_gripper(action, joint_names)
        elif rule:
            action = motion_gripper(action, joint_names, rule)
        if arm_path is not None:
            now = arm_path[min(step, len(arm_path) - 1)]
            action[0][ROBOT]["dof_pos_target"].update({jn: float(now[k]) for k, jn in enumerate(joint_names) if k not in finger_cols})
        if right_fingers is not None:
            opening = right_fingers(qpos, obs.objects[grasped].root_state[0, :3].cpu().numpy())
            action[0][ROBOT]["dof_pos_target"].update({joint_names[k]: opening for k in finger_cols})
        sync()
        t1 = time.perf_counter()
        obs, _, success, _, _ = env.step(action)
        t2 = time.perf_counter()

        cmd = np.array([action[0][ROBOT]["dof_pos_target"][jn] for jn in joint_names], dtype=np.float32)
        closed_once = closed_once or bool(cmd[finger_cols[0]] < FINGER_THRESHOLD)
        rs_after = obs.robots[ROBOT]
        fingers_after = rs_after.joint_pos[0, finger_cols].cpu().numpy()
        chk = bool(success[0])
        ra = release_aware(chk, closed_once, fingers_after) if needs_release else bool(chk and closed_once)
        log["cmd"].append(cmd)
        log["qpos"].append(qpos)
        log["bowl"].append(obs.objects[grasped].root_state[0, :3].cpu().numpy())
        log["plate"].append(obs.objects[target].root_state[0, :3].cpu().numpy())
        log["grip"].append(grip_fn(rs_after.body_state))
        if poses:
            log["poses"].append([obs.objects[o].root_state[0, :7].cpu().numpy() for o in poses])
        log["checker"].append(chk)
        log["release_aware"].append(ra)
        log["policy_ms"].append((t1 - t0) * 1e3)
        log["sim_ms"].append((t2 - t1) * 1e3)
        log["replan"].append(replan)
        run = run + 1 if ra else 0
        if run >= args.settle_steps:
            break
    log = {k: np.asarray(v) for k, v in log.items()}
    log["qpos_final"] = obs.robots[ROBOT].joint_pos[0].cpu().numpy()
    return log, frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--states", choices=["heldout", "seen"], default="heldout")
    ap.add_argument("--states_file", default=None, help="overrides --states")
    ap.add_argument("--episodes", default=None, help="range a:b of state indices (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_step", type=int, default=300)
    ap.add_argument("--settle_steps", type=int, default=10, help="stop after release-aware success held this many steps")
    ap.add_argument("--gripper_threshold", action="store_true", help="A2A-Th")
    ap.add_argument("--video_every", type=int, default=0, help="save a video every N episodes (0 = none)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch

    from metasim.utils.demo_util import get_traj
    from metasim.utils.setup_util import get_robot

    os.chdir(ROOT)
    out = pathlib.Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    if args.video_every:
        (out / "videos").mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        args.device = "cpu"

    t_launch = time.time()
    env, scenario = make_env(args.device)
    policy_runner, info = load_policy_runner(args.ckpt, scenario, args.device, out)
    joint_names = sorted(scenario.robots[0].joint_limits.keys())
    finger_cols = [i for i, n in enumerate(joint_names) if "finger" in n]
    states_file = args.states_file or STATE_FILES[args.states]
    init_states, _, _ = get_traj(states_file, get_robot(ROBOT), env.handler)
    a, b = (0, len(init_states)) if args.episodes is None else map(int, args.episodes.split(":"))
    b = min(b, len(init_states))

    obs, _ = env.reset(states=[init_states[a]])
    args._grip_fn, grip_label = grip_point_fn(obs.robots[ROBOT].body_names)
    config = {
        "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
        "states_file": states_file,
        "checkpoint": info,
        "joint_names": joint_names,
        "finger_cols": finger_cols,
        "grip_point": grip_label,
        "launch_s": round(time.time() - t_launch, 1),
    }
    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"[eval] {info['policy_name'] or info['policy_target']} seed {info['seed']} | states {states_file} [{a}:{b}] "
          f"| gripper_threshold={args.gripper_threshold} | grip point = {grip_label} | launch {config['launch_s']} s", flush=True)

    jsonl = out / "episodes.jsonl"
    done = set()
    rows = []
    if jsonl.exists():
        for line in open(jsonl):
            r = json.loads(line)
            done.add(r["episode"])
            rows.append(r)
    for ep in range(a, b):
        if ep in done:
            continue
        t0 = time.time()
        want_video = bool(args.video_every) and (ep - a) % args.video_every == 0
        log, frames = run_episode(env, policy_runner, init_states[ep], joint_names, finger_cols, args, want_video)
        m = episode_metrics(log, finger_cols, args.settle_steps)
        m = {"episode": ep, **m, "wall_s": round(time.time() - t0, 1)}
        np.savez_compressed(out / "episodes" / f"{ep:04d}.npz", **log)
        if frames:
            import imageio.v2 as iio

            iio.mimwrite(str(out / "videos" / f"{ep:04d}.mp4"), frames, fps=20)
        with open(jsonl, "a") as f:
            f.write(json.dumps(m) + "\n")
        rows.append(m)
        ok = sum(r["success_release_aware"] for r in rows)
        print(f"[eval] ep {ep:4d} {'OK ' if m['success_release_aware'] else 'FAIL'} {m['failure'] or '':10s} "
              f"steps {m['steps']:3d} switches {m['n_gripper_switches']} | policy {m['policy_ms_mean']:.1f} ms sim {m['sim_ms_mean']:.1f} ms "
              f"| {m['wall_s']:.0f} s | running {ok}/{len(rows)}", flush=True)
    s = summarize(sorted(rows, key=lambda r: r["episode"]))
    with open(out / "summary.json", "w") as f:
        json.dump(s, f, indent=2)
    print("[eval] summary " + json.dumps(s), flush=True)
    os._exit(0)  # metasim handlers can hang on close


if __name__ == "__main__":
    main()
