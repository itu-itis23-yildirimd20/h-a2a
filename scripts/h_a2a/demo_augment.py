"""
More training episodes from the same human demonstrations, made in simulation. Two independent parts:

    new positions   the hand path of a demonstration is moved with the objects: a shift of the pan also shifts the grasp, a shift
                    of the plate also shifts the release, and the shift changes slowly in between (the idea of MimicGen,
                    Mandlekar et al. 2023). On Stack Cube the hand also turns with the cube. Joint targets come from inverse
                    kinematics.
    recovery        the executed commands are disturbed, the labels are not: smooth offsets on the arm targets and gripper
                    switches that come too late (the idea of DART, Laskey et al. 2017). The demonstrations contain only
                    good behaviour, so a policy that leaves their path or misses a switch has never seen what to do next.

Every episode is replayed in MuJoCo and kept only if the task succeeds at its end, exactly as the human demonstrations are.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np
from task_sim import ARM, ROBOT, TaskSpec, action_matrix, trim_still_tail

MARGIN = 12  # steps before and after a gripper switch in which the hand keeps the full shift of the object


@dataclass(frozen=True)
class Augment:
    copies: int = 0  # new episodes per demonstration
    move: bool = False  # new object positions and arm starts
    arm_std: float = 0.0  # disturbance of the executed arm targets, rad
    max_delay: int = 0  # gripper switches come up to this many steps late


# ---------------------------------------------------------------------------------------- recovery


def smooth_noise(rng, n: int, std: float, tau: float = 20.0, knot: int = 40) -> np.ndarray:
    """
    (n, 7) random joint offsets in rad: an Ornstein-Uhlenbeck process with time constant tau and standard deviation std, times an
    amplitude that changes slowly between 0 and 1, so that quiet stretches follow disturbed ones.
    """
    x, keep = np.zeros((n, len(ARM))), np.exp(-1.0 / tau)
    for t in range(1, n):
        x[t] = keep * x[t - 1] + std * np.sqrt(1.0 - keep**2) * rng.normal(size=len(ARM))
    knots = np.arange(0, n + knot, knot)
    return x * np.interp(np.arange(n), knots, rng.uniform(0.0, 1.0, len(knots)))[:, None]


def disturb(actions: np.ndarray, rng, arm_std: float, max_delay: int) -> tuple[np.ndarray, np.ndarray]:
    """
    One disturbed replay of a demonstration: (labels, executed), both (T', 9).
        gripper  every switch comes 0 to max_delay steps late. The arm waits where the switch belongs, the label already says
                 "switch now".
        arm      smooth random offsets are added to the executed targets. The label stays the demonstrated target, which leads
                 back to the demonstrated path.
    """
    closed = actions[:, 0] < 0.02
    index, late = [], []
    for t in range(len(actions)):
        wait = int(rng.integers(0, max_delay + 1)) if t and closed[t] != closed[t - 1] else 0
        index += [t] * (wait + 1)
        late += [True] * wait + [False]
    labels = actions[index]
    executed = labels.copy()
    for i in np.flatnonzero(late):  # the command before the switch is still active
        executed[i, :2] = executed[i - 1, :2]
    if arm_std:
        executed[:, 2:] += smooth_noise(rng, len(executed), arm_std)
    return labels, executed


# ---------------------------------------------------------------------------------------- new positions


class HandIK:
    """Forward and inverse kinematics of the Franka hand, on a private copy of the simulator state."""

    def __init__(self, env):
        import mujoco

        self.mj = mujoco
        self.model = env.handler.physics.model.ptr
        self.data = mujoco.MjData(self.model)
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{ROBOT}/panda_hand")
        joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{ROBOT}/{j}") for j in ARM]
        self.qpos, self.dof = self.model.jnt_qposadr[joints], self.model.jnt_dofadr[joints]
        self.low, self.high = self.model.jnt_range[joints].T

    def pose(self, q):
        """Position and quaternion of the hand for 7 arm joints."""
        self.data.qpos[self.qpos] = q
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)
        return self.data.xpos[self.body].copy(), self.data.xquat[self.body].copy()

    def turned(self, quat, angle: float):
        """The orientation quat after a further turn by angle about the vertical axis."""
        out = np.zeros(4)
        self.mj.mju_mulQuat(out, np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]), quat)
        return out

    def solve(self, q, pos, quat, steps: int = 10, damping: float = 1e-4):
        """Joints near q that bring the hand to a pose, and the remaining error (m or rad, largest component)."""
        q, error = np.array(q, float), np.zeros(6)
        jp, jr, inv, diff = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv)), np.zeros(4), np.zeros(4)
        for step in range(steps + 1):
            p, r = self.pose(q)
            error[:3] = pos - p
            self.mj.mju_negQuat(inv, r)
            self.mj.mju_mulQuat(diff, quat, inv)
            self.mj.mju_quat2Vel(error[3:], diff, 1.0)
            if np.abs(error).max() < 1e-5 or step == steps:
                break
            self.mj.mj_jacBody(self.model, self.data, jp, jr, self.body)
            J = np.concatenate([jp, jr])[:, self.dof]
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), error), self.low, self.high)
        return q, float(np.abs(error).max())


def shift_profile(actions: np.ndarray, spec: TaskSpec, grasped: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    (T, k) shift of the hand at every step, k = 2 (x, y) or 3 (and the angle): 0 at the start, that of the grasped object around all of
    its grasps, that of the target around the last release, linear in between.
    """
    closed = actions[:, 0] < 0.02
    events = np.flatnonzero(np.diff(closed.astype(int))) + 1
    events = events[spec.pick_event :]  # the first ones can belong to a fixed object (stove knob)
    assert len(events) >= 1 and closed[events[0]], "the demonstration does not grasp the object"
    before = np.flatnonzero(np.diff(closed.astype(int))) + 1
    start = before[spec.pick_event - 1] if spec.pick_event else 0
    released = len(events) % 2 == 0
    last_close = events[-2] if released else events[-1]
    end = events[-1] if released else len(actions) - 1
    margin = lambda gap: min(MARGIN, max(gap // 3, 0))  # noqa: E731
    knots = [
        (start, np.zeros(len(grasped))),
        (events[0] - margin(events[0] - start), grasped),
        (last_close + margin(end - last_close), grasped),
        (end - margin(end - last_close), target),
    ]
    t, v = np.array([k[0] for k in knots], float), np.stack([k[1] for k in knots])
    assert (np.diff(t) > 0).all(), t
    return np.stack([np.interp(np.arange(len(actions)), t, v[:, i]) for i in range(len(grasped))], 1)


def quarter_turn(quat) -> float:
    """Smallest angle in rad about the vertical axis that aligns a cube with the axes of the table, between -pi/4 and pi/4."""
    w, x, y, z = np.ravel(quat).astype(float)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(np.pi / 4 - (yaw + np.pi / 4) % (np.pi / 2))


def shift_path(ik: HandIK, spec: TaskSpec, actions: np.ndarray, shift: dict[str, np.ndarray], turn: float = 0.0, center: np.ndarray | None = None) -> np.ndarray | None:
    """
    (T, 9) targets of a demonstration for objects moved by shift (name: x, y), or None when the inverse kinematics finds no exact solution.
    turn: the grasped object, which stood at center (x, y), is also turned by this angle in rad. The hand turns with it and stays turned.
    """
    zero = np.zeros(2)
    grasped, target = shift.get(spec.grasped, zero), shift.get(spec.target, zero)
    if turn:  # the hand is not exactly above the center, and that distance turns too
        grasp = np.flatnonzero(np.diff((actions[:, 0] < 0.02).astype(int)) == 1)[spec.pick_event // 2] + 1
        x, y = ik.pose(actions[grasp, 2:])[0][:2] - center
        c, s = np.cos(turn), np.sin(turn)
        beside = np.array([(c - 1) * x - s * y, s * x + (c - 1) * y])
        grasped, target = np.r_[grasped + beside, turn], np.r_[target + beside, turn]
    offsets = shift_profile(actions, spec, grasped, target)
    out = actions.copy()
    for t in np.flatnonzero(np.abs(offsets).max(1) > 1e-7):
        pos, quat = ik.pose(actions[t, 2:])
        if turn:
            quat = ik.turned(quat, offsets[t, 2])
        out[t, 2:], error = ik.solve(actions[t, 2:], pos + [*offsets[t, :2], 0.0], quat)
        if error > 2e-3:
            return None
    return out


def shift_start(path: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """The same targets for an arm that starts delta away; the difference fades out in 40 steps."""
    out = path.copy()
    out[:, 2:] += delta * np.clip(1.0 - np.arange(len(out)) / 40.0, 0.0, None)[:, None]
    return out


def move_demo(ik: HandIK, spec: TaskSpec, init_state: dict, actions: np.ndarray, rng, arm: tuple[np.ndarray, ...]):
    """
    A demonstration for new object positions (uniform in spec.boxes) and a new arm start: (initial state, (T, 9) targets), or None
    when the inverse kinematics finds no exact solution. arm = mean, std, min, max of the demonstrated arm starts.
    With spec.moved_only the objects, which are cubes there, are also turned back to the axes of the table.
    """
    import torch

    state = copy.deepcopy(init_state)
    shift, turn, center = {}, 0.0, None
    for name, (x0, x1, y0, y1) in spec.boxes.items():
        pos = torch.as_tensor(state["objects"][name]["pos"]).clone().float()
        if spec.moved_only:
            if name == spec.grasped:
                turn, center = quarter_turn(state["objects"][name]["rot"]), pos[:2].numpy().copy()
            state["objects"][name]["rot"] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        new = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        shift[name] = new - pos[:2].numpy()
        pos[:2] = torch.as_tensor(new)
        state["objects"][name]["pos"] = pos
    path = shift_path(ik, spec, actions, shift, turn, center)
    if path is None:
        return None
    mean, std, low, high = arm
    dof = state["robots"][ROBOT]["dof_pos"]
    start = np.clip(rng.normal(mean, std), low, high)
    delta = start - np.array([float(dof[j]) for j in ARM])
    for j, v in zip(ARM, start):
        dof[j] = torch.full_like(dof[j], v) if torch.is_tensor(dof[j]) else np.full_like(dof[j], v)
    return state, shift_start(path, delta)


# ---------------------------------------------------------------------------------------- shared by collect_task.py and state_study.py


def episodes(env, spec: TaskSpec, init: list, actions: list, numbers, gripper: str, augment: Augment, record, tries: int = 4, lost: bool = False):
    """
    Replay the demonstrations `numbers` and, for each one that works, make augment.copies new episodes (up to `tries` attempts each).
    record(initial state, labels, executed) runs one replay and returns (log, success at the end).
    Yields (row, log); log is None when the replay failed.
    A task with moved_only gets one moved episode per demonstration and not the demonstration itself.
    lost: the robot executes the commands, but the labels are the finger positions that the file stores in their place. For a file that
    stores commands, the caller has to put the positions of the replay there (finger_positions).
    """
    from roboverse_learn.il.policies.h_a2a.gripper_commands import command_targets

    if spec.moved_only:
        augment = replace(augment, copies=augment.copies or 1, move=True)
    starts = np.array([[float(s["robots"][ROBOT]["dof_pos"][j]) for j in ARM] for s in init])
    arm = starts.mean(0), starts.std(0), starts.min(0), starts.max(0)
    ik = HandIK(env) if augment.copies and augment.move else None
    assert not (lost and augment.max_delay), "the file has no finger positions for steps that a delay adds"
    for i in numbers:
        demo = action_matrix(actions[i])
        in_file = demo[:, :2].copy()
        demo[:, :2] = command_targets(in_file, gripper)
        demo = trim_still_tail(demo)
        for c in range(1 if spec.moved_only else 0, 1 + augment.copies):  # copy 0 = the demonstration itself
            rng, ok = np.random.default_rng([i, c]), False
            for trial in range(1 if c == 0 else tries):
                state, labels, executed = init[i], demo, demo
                if c and augment.move:
                    moved = move_demo(ik, spec, init[i], demo, rng, arm)
                    if moved is None:
                        continue
                    state, labels = moved
                    executed = labels
                if c and (augment.arm_std or augment.max_delay):
                    labels, executed = disturb(labels, rng, augment.arm_std, augment.max_delay)
                if lost:
                    labels = np.concatenate([in_file[: len(labels)], labels[:, 2:]], 1)
                log, ok = record(state, labels, executed)
                yield {"demo": i, "copy": c, "trial": trial, "steps": len(labels), "kept": bool(ok)}, log if ok else None
                if ok:
                    break
            if c == 0 and not ok:
                break  # no new episodes from a demonstration that does not work


def finger_positions(states: np.ndarray) -> np.ndarray:
    """(T, 9) measured joints of one episode -> (T, 2) finger targets as the LIBERO files have them: the position one step later."""
    from roboverse_learn.il.policies.h_a2a.gripper_commands import positions_as_targets

    return positions_as_targets(np.concatenate([states[1:, :2], states[-1:, :2]]))
