"""
Does the simulator hold an object the way LIBERO recorded it? Replays the demonstrations of a LIBERO task with the recovered gripper
commands and compares the path of the grasped object with the recorded one, for each contact dimension of the fingers.

    python scripts/h_a2a/contact_study.py --task stove_pan       # about 1 minute per dimension on one CPU core
    python scripts/h_a2a/contact_study.py --task bowl

MuJoCo contacts of dimension 3 only resist sliding. The LIBERO objects also have a friction against twisting (friction="0.95 0.3 0.1"),
which needs dimension 4. RoboVerse's fingers have 3, LIBERO's finger meshes 4.

    path    distance to the recorded position while the recorded object is more than 3 cm up (median of an episode)
    tilt    angle between the object's up direction now and at the start, while it is more than 3 cm up (median of an episode)
    others  episodes in which an object that the robot should leave alone is tilted by more than 15 degrees at some step

Results: eval_outputs/contact_study/<task>.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
from task_sim import ROBOT, ROOT, SPECS, action_dict, action_matrix, load_traj, make_env, read_traj, set_finger_condim

LIFTED = 0.03
LAG = 5  # the simulated object may follow the recorded one by up to this many steps


def tilt(rot: np.ndarray) -> np.ndarray:
    """(T, 4) orientations (w, x, y, z) -> (T,) degrees between the up direction of the first step and of every step."""
    w, x, y, z = np.asarray(rot, dtype=np.float64).T
    up = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1)  # world up in the object's frame
    return np.degrees(np.arccos(np.clip(up @ up[0], -1, 1)))


def recorded(episode: dict, name: str) -> np.ndarray:
    """(T, 7) position and orientation of an object in the states that LIBERO stored."""
    return np.array([np.r_[np.ravel(s[name]["pos"]), np.ravel(s[name]["rot"])] for s in episode["states"]], dtype=np.float64)


def compare(sim: np.ndarray, rec: np.ndarray) -> dict:
    n = min(len(rec), len(sim) - LAG)
    up = rec[:n, 2] - rec[0, 2] > LIFTED
    height = sim[:, 2] - sim[0, 2]
    return {
        "path": min(float(np.median(np.linalg.norm(sim[k : k + n][up, :3] - rec[:n][up, :3], axis=1))) for k in range(LAG)),
        "tilt": float(np.median(tilt(sim[:, 3:])[height > LIFTED])) if (height > LIFTED).any() else 0.0,
        "tilt_recorded": float(np.median(tilt(rec[:, 3:])[:n][up])),
        "highest": float(height.max()),
        "highest_recorded": float((rec[:, 2] - rec[0, 2]).max()),
    }


def main():
    from roboverse_learn.il.policies.h_a2a.gripper_commands import MODES, command_targets

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=[k for k, s in SPECS.items() if "libero" in s.task], required=True)
    ap.add_argument("--condim", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--gripper", choices=MODES, default="motion")
    ap.add_argument("--demos", type=int, nargs=2, default=(0, 50), help="index range")
    a = ap.parse_args()
    os.chdir(ROOT)
    spec = SPECS[a.task]
    others = [o for o in spec.objects if o not in (spec.grasped, spec.target)]
    env = make_env(spec, camera=False)
    init, actions = load_traj(env, spec.traj)
    files = read_traj(spec.traj)[ROBOT]
    out = {}
    for condim in a.condim:
        set_finger_condim(env.handler.physics.model.ptr, condim)
        rows = []
        for i in range(*a.demos):
            A = action_matrix(actions[i])
            A[:, :2] = command_targets(A[:, :2], a.gripper)
            env.reset(states=[init[i]])
            log, reached = {o: [] for o in (spec.grasped, *others)}, False
            for t in range(len(A) + 20):
                obs, _, success, _, _ = env.step(action_dict(A[min(t, len(A) - 1)]))
                reached |= bool(success[0])
                for o, x in log.items():
                    x.append(obs.objects[o].root_state[0, :7].cpu().numpy())
            knocked = any(tilt(np.array(log[o])[:, 3:]).max() > 15 for o in others)
            knocked_recorded = any(tilt(recorded(files[i], o)[:, 3:]).max() > 15 for o in others)
            rows.append({"demo": i, "reached": reached, "others": knocked, "others_recorded": knocked_recorded, **compare(np.array(log[spec.grasped]), recorded(files[i], spec.grasped))})
        out[condim] = rows
        m = {k: np.median([r[k] for r in rows]) for k in ("path", "tilt", "tilt_recorded", "highest", "highest_recorded")}
        print(
            f"{a.task} condim {condim}: reached {sum(r['reached'] for r in rows)}/{len(rows)}, path {100 * m['path']:.1f} cm, "
            f"tilt {m['tilt']:.0f} (recorded {m['tilt_recorded']:.0f}) degrees, highest point {100 * m['highest']:.0f} (recorded {100 * m['highest_recorded']:.0f}) cm, "
            f"others knocked over {sum(r['others'] for r in rows)} (recorded {sum(r['others_recorded'] for r in rows)})",
            flush=True,
        )
    path = ROOT / "eval_outputs" / "contact_study" / f"{a.task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    sys.stdout.flush()
    os._exit(0)  # metasim handlers can hang on close


if __name__ == "__main__":
    main()
