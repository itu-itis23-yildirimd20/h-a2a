"""
Tasks, initial states and the MuJoCo environment shared by the multi-task scripts (collect_task.py, evaluate_task.py,
state_study.py). The Bowl scripts of the first stage (evaluate.py, collect_bowl.sh, ...) do not depend on this file.
"""

from __future__ import annotations

import copy
import gzip
import os
import pathlib
import pickle
from dataclasses import dataclass, field, replace

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
ROBOT = "franka"
FINGERS = ("panda_finger_joint1", "panda_finger_joint2")
ARM = tuple(f"panda_joint{i}" for i in range(1, 8))
JOINTS = FINGERS + ARM  # sorted order, the 9-d layout of every zarr and policy
OPEN_MEASURED = 0.015  # release-aware success: both measured fingers at least this open
LIBERO = "roboverse_data/trajs/libero90"


@dataclass(frozen=True)
class TaskSpec:
    key: str  # short name used in paths
    task: str  # RoboVerse registry name
    traj: str  # demonstration file
    grasped: str  # object the gripper has to hold (diagnostics)
    target: str  # object it has to end on (diagnostics)
    objects: tuple[str, ...]  # objects in the low-dimensional observation of state_study.py
    camera_pos: tuple[float, float, float]
    max_step: int
    demos: tuple[int, int]  # demonstrations used for training
    needs_release: bool  # success requires an open gripper at the end
    cubes: tuple[str, ...] = ()  # objects that look the same after a quarter turn (state_study.py)
    pick_event: int = 0  # number of gripper switches before the first grasp of `grasped` (demo_augment.py)
    has_commands: bool = False  # the file stores the gripper commands; the LIBERO files store finger positions instead (gripper_commands.py)
    finger_condim: int = 3  # MuJoCo contact dimension of the fingers: 3 slides (RoboVerse), 4 also resists twisting
    # new initial states: box (x_lo, x_hi, y_lo, y_hi) per moving object. None = the file has spare demonstrations
    boxes: dict | None = field(default=None, hash=False)
    # the demonstrations start outside the boxes and turned: for training they are moved into the boxes and turned back (demo_augment.py)
    moved_only: bool = False
    test_demos: tuple[int, int] | None = None
    dev_demos: tuple[int, int] | None = None


SPECS = {
    "bowl": TaskSpec(
        key="bowl",
        task="libero_90.kitchen_scene1_put_the_black_bowl_on_the_plate",
        traj=f"{LIBERO}/libero_90_kitchen_scene1_put_the_black_bowl_on_the_plate_traj_v2.pkl",
        grasped="akita_black_bowl",
        target="plate",
        objects=("akita_black_bowl", "plate"),
        camera_pos=(2.0, 0.0, 2.0),
        max_step=300,
        demos=(0, 50),
        needs_release=True,
        boxes={"akita_black_bowl": (-0.025, 0.025, -0.025, 0.025), "plate": (-0.025, 0.025, 0.225, 0.275)},
    ),
    "stove_pan": TaskSpec(
        key="stove_pan",
        task="libero_90.kitchen_scene3_turn_on_the_stove_and_put_the_frying_pan_on_it",
        traj=f"{LIBERO}/libero_90_kitchen_scene3_turn_on_the_stove_and_put_the_frying_pan_on_it_traj_v2.pkl",
        grasped="chefmate_8_frypan",
        target="flat_stove",
        objects=("chefmate_8_frypan", "flat_stove", "moka_pot"),
        camera_pos=(2.0, 0.0, 2.0),
        max_step=500,
        demos=(0, 50),
        needs_release=True,
        pick_event=2,  # the stove knob is grasped and released first
        boxes={"chefmate_8_frypan": (-0.075, -0.025, -0.275, -0.225), "moka_pot": (0.025, 0.075, -0.025, 0.025)},
    ),
    "stack_cube": TaskSpec(
        key="stack_cube",
        task="maniskill.stack_cube",
        traj="roboverse_data/trajs/maniskill/stack_cube/v2/franka_v2.pkl.gz",
        grasped="cube",
        target="base",
        objects=("cube", "base"),
        camera_pos=(1.0, 0.0, 0.75),
        max_step=300,
        demos=(0, 100),
        needs_release=False,  # the demonstrations end while the cube is still held
        has_commands=True,
        cubes=("cube", "base"),
        test_demos=(900, 1000),
        dev_demos=(800, 900),
    ),
}

# The cubes start anywhere in a 35 x 50 cm area. In the state-based study A2A reaches 0.70 on the 99 starts it was trained on but
# 0.17 on new ones, and 0.40 on new ones with 300 demonstrations (one seed each).
SPECS["stack_cube_300"] = replace(SPECS["stack_cube"], key="stack_cube_300", demos=(0, 300))

# With camera images 300 demonstrations are not enough for that area either: 0.12 to 0.15 on new starts for every method, 10 of 15 on starts
# seen in training. Here the cubes start as the objects of the LIBERO tasks do: each in a 5 x 5 cm box, never turned.
SPECS["stack_cube_near"] = replace(
    SPECS["stack_cube"],
    key="stack_cube_near",
    boxes={"cube": (-0.025, 0.025, -0.105, -0.055), "base": (-0.025, 0.025, 0.055, 0.105)},
    moved_only=True,
)

# In RoboVerse the pan turns in the hand: it hangs 25 degrees down where LIBERO recorded 9, and the moka pot is knocked over in 28 of
# 50 replays (LIBERO: 2). The LIBERO objects have a friction against twisting, but it has no effect with contact dimension 3. With 4 the
# pan follows its recorded path (contact_study.py). Bowl and Stack Cube replay the same either way and stay as RoboVerse has them.
SPECS["stove_pan_firm"] = replace(SPECS["stove_pan"], key="stove_pan_firm", finger_condim=4)


# ---------------------------------------------------------------------------------------- initial states


def read_traj(path):
    path = ROOT / path
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        return pickle.load(f)


def sample_states(data: dict, boxes: dict, n: int, seed: int, unturned: bool = False) -> list[dict]:
    """
    n new initial states: xy of every object in `boxes` uniform in its box, arm joints ~ N(file mean, file std) clipped to
    the range of the file, everything else copied from demonstration 0. Same recipe as make_heldout_states.py.
    unturned: the objects in the boxes have no rotation, whatever demonstration 0 has.
    """
    eps = data[ROBOT]
    rng = np.random.default_rng(seed)
    q = np.array([[np.ravel(e["init_state"][ROBOT]["dof_pos"][j])[0] for j in ARM] for e in eps])
    out = []
    for _ in range(n):
        s = copy.deepcopy(eps[0]["init_state"])
        for name, (x0, x1, y0, y1) in boxes.items():
            if unturned:
                s[name]["rot"] = [1.0, 0.0, 0.0, 0.0]
            s[name]["pos"] = [float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)), float(np.ravel(s[name]["pos"])[2])]
        for j, v in zip(ARM, np.clip(rng.normal(q.mean(0), q.std(0)), q.min(0), q.max(0))):
            s[ROBOT]["dof_pos"][j] = np.asarray([v], dtype=np.asarray(s[ROBOT]["dof_pos"][j]).dtype)
        out.append(s)
    return out


def state_file(spec: TaskSpec, split: str, n: int = 100) -> tuple[str, tuple[int, int]]:
    """
    Trajectory file and index range that hold the initial states of a split.
        demos  the training demonstrations
        test   100 unseen states, only for final numbers
        dev    100 other unseen states, for every choice made along the way
    """
    if split == "demos":
        return spec.traj, spec.demos
    assert split in ("test", "dev"), split
    if spec.boxes is None:
        return spec.traj, spec.test_demos if split == "test" else spec.dev_demos
    seed = {"test": 20261213, "dev": 777}[split]
    src = pathlib.Path(spec.traj)
    path = src.with_name(src.name.split(".")[0].removesuffix("_v2") + "_near" * spec.moved_only + f"_{split}{n}_v2.pkl")
    if not (ROOT / path).exists():
        data = read_traj(src)
        eps = []
        for s in sample_states(data, spec.boxes, n, seed, unturned=spec.moved_only):
            ep = copy.deepcopy(data[ROBOT][0])
            ep["init_state"] = s
            eps.append(ep)
        tmp = ROOT / path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump({ROBOT: eps, "metadata": {**data.get("metadata", {}), "num_episodes": n, "seed": seed}}, f)
        os.replace(tmp, ROOT / path)
    return str(path), (0, n)


# ---------------------------------------------------------------------------------------- simulator


def make_env(spec: TaskSpec, camera: bool, device: str = "cpu"):
    """The task in MuJoCo. camera=True adds the 256 x 256 rgb camera and the lights of the released evaluate()."""
    from metasim.scenario.cameras import PinholeCameraCfg
    from metasim.scenario.lights import DiskLightCfg, SphereLightCfg
    from metasim.task.registry import get_task_class

    cls = get_task_class(spec.task)
    kw = {"cameras": []}
    if camera:
        kw = {
            "cameras": [
                PinholeCameraCfg(
                    name="camera0", data_types=["rgb"], width=256, height=256, pos=spec.camera_pos, look_at=(0.0, 0.0, 0.0)
                )
            ],
            "lights": [
                DiskLightCfg(name="ceiling_main", intensity=12000.0, color=(1.0, 1.0, 1.0), radius=1.2, pos=(0.0, 0.0, 2.8), rot=(0.7071, 0.0, 0.0, 0.7071)),
                *[
                    SphereLightCfg(name=f"ceiling_{n}", intensity=5000.0, color=(1.0, 1.0, 1.0), radius=0.6, pos=(x, y, 2.5))
                    for n, x, y in (("ne", 1.0, 1.0), ("nw", -1.0, 1.0), ("sw", -1.0, -1.0), ("se", 1.0, -1.0))
                ],
            ],
        }
    scenario = cls.scenario.update(robots=[ROBOT], simulator="mujoco", num_envs=1, headless=True, **kw)
    env = cls(scenario, device=device)
    set_finger_condim(env.handler.physics.model.ptr, spec.finger_condim)
    return env


def set_finger_condim(model, condim: int):
    """Contact dimension of every finger geom of a MuJoCo model; a contact takes the larger one of its two geoms."""
    import mujoco

    for i in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[i]) or ""
        if "finger" in body:
            model.geom_condim[i] = condim


def load_traj(env, path: str):
    """(initial states, actions) of a trajectory file, in the format env.reset / env.step expect."""
    from metasim.utils.demo_util import get_traj
    from metasim.utils.setup_util import get_robot

    init, actions, _ = get_traj(path, get_robot(ROBOT), env.handler)
    return init, actions


def action_matrix(actions) -> np.ndarray:
    """List of RoboVerse action dicts -> (T, 9) joint targets in the JOINTS order."""
    get = lambda a: a["dof_pos_target"] if "dof_pos_target" in a else a[ROBOT]["dof_pos_target"]  # noqa: E731
    return np.array([[float(np.ravel(get(a)[j])[0]) for j in JOINTS] for a in actions])


def trim_still_tail(actions: np.ndarray, tol: float = 2e-3) -> np.ndarray:
    """
    Cut the steps at the end of a (T, 9) target sequence in which nothing moves any more. Every Stack Cube file is padded to
    248 steps: a median of 117 of them hold the finished pose, so almost half of the training windows would show a robot
    that stands still. The LIBERO files have no such tail (at most 3 steps).
    """
    moving = np.flatnonzero(np.abs(actions - actions[-1]).max(axis=1) >= tol)
    return actions[: moving[-1] + 2] if len(moving) else actions[:1]


def action_dict(row) -> list[dict]:
    return [{ROBOT: {"dof_pos_target": {j: float(v) for j, v in zip(JOINTS, row)}}}]


def pose_features(pose: np.ndarray, cube: bool) -> np.ndarray:
    """
    (7,) position + quaternion (w, x, y, z) -> the same pose with w >= 0, because q and -q are one rotation. A cube also gets
    cos and sin of four times its yaw, which do not change after a quarter turn.
    """
    pos, q = pose[:3], pose[3:7] * (-1.0 if pose[3] < 0 else 1.0)
    if not cube:
        return np.concatenate([pos, q])
    yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    return np.concatenate([pos, q, [np.cos(4 * yaw), np.sin(4 * yaw)]])


def observe(obs, spec: TaskSpec) -> tuple[np.ndarray, np.ndarray]:
    """(9,) measured joints and the (D,) pose features (and joints) of the task objects."""
    q = obs.robots[ROBOT].joint_pos[0].cpu().numpy().astype(np.float32)
    parts = []
    for name in spec.objects:
        o = obs.objects[name]
        parts.append(pose_features(o.root_state[0, :7].cpu().numpy(), name in spec.cubes))
        jp = getattr(o, "joint_pos", None)
        if jp is not None:
            parts.append(jp[0].cpu().numpy())
    return q, np.concatenate(parts).astype(np.float32)


def fingers_open(q: np.ndarray) -> bool:
    return bool(np.all(np.abs(q[:2]) >= OPEN_MEASURED))
