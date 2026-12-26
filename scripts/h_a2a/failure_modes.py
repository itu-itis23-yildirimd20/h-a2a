"""
What went wrong in the failed rollouts, from the object poses that evaluate_task.py logs:

    python scripts/h_a2a/failure_modes.py --store <folder> [<folder> ...] --split test

Every failure gets the first name that fits:

    tipped       the object was tilted more than 15 degrees before the hand closed on it
    not lifted   it never rose 5 cm
    knocked over it was lifted, but another object was tilted more than 15 degrees (the moka pot on Stove + Pan)
    not released it reached the target, but success also needs an open hand
    misplaced    it was lifted and never reached the target

A close command belongs to the object if the hand is nearer to it than to the target; on Stove + Pan the first one belongs to the knob
of the stove.

An object that is tipped before the hand closes on it is the arm's failure: no gripper command can save that rollout. The last column
leaves those rollouts out and gives the success of the others, so that methods with a different hand can be compared by their hand.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import tarfile

import numpy as np

MODES = ("tipped", "not lifted", "knocked over", "not released", "misplaced")
TILT, LIFT, CLOSED = 15.0, 0.05, 0.02  # degrees, metres, metres


def tilt(quat) -> np.ndarray:
    """Angle in degrees between the object's upward direction at the start and at every step. quat: (T, 4), (w, x, y, z)."""
    w, x, y, z = np.asarray(quat, float).T
    up = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)  # world up, seen from the object
    return np.degrees(np.arccos(np.clip(up @ up[0], -1, 1)))


def grasp_step(log, grasped: int, target: int) -> int:
    """First step with a close command that belongs to the object, the length of the episode if there is none."""
    closed = log["cmd"][:, 0] < CLOSED
    starts = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
    away = np.linalg.norm(log["poses"][:, :, :3] - log["grip"][:, None], axis=2)
    return next((int(t) for t in starts if away[t, grasped] < away[t, target]), len(closed))


def failure_mode(log, grasped: int = 0, target: int = 1) -> str:
    """Name for one failed rollout. grasped, target: their places in log["poses"], (T, objects, 7)."""
    poses = np.asarray(log["poses"], float)
    tilted = np.stack([tilt(poses[:, k, 3:]) > TILT for k in range(poses.shape[1])], 1)
    if tilted[: grasp_step(log, grasped, target) + 1, grasped].any():
        return "tipped"
    if (poses[:, grasped, 2] - poses[0, grasped, 2]).max() < LIFT:
        return "not lifted"
    if np.delete(tilted, grasped, 1).any():
        return "knocked over"
    return "not released" if np.asarray(log["checker"]).any() else "misplaced"


def episodes(run: pathlib.Path):
    """(number, arrays) of a run, from its folder or from the archive that run_task.py stores."""
    if (run / "episodes").is_dir():
        for f in sorted((run / "episodes").glob("*.npz")):
            yield int(f.stem), np.load(f)
    else:
        with tarfile.open(run / "episodes.tar") as tar:
            for m in tar:
                if m.name.endswith(".npz"):
                    yield int(pathlib.PurePath(m.name).stem), np.load(io.BytesIO(tar.extractfile(m).read()))


def count(run: pathlib.Path) -> dict:
    """{"rollouts": n, "failures": n, mode: n} of one run."""
    rows = {r["episode"]: r for r in map(json.loads, open(run / "episodes.jsonl"))}
    out = {"rollouts": len(rows), "failures": 0, **dict.fromkeys(MODES, 0)}
    for number, log in episodes(run):
        if number in rows and not rows[number]["success_release_aware"]:
            out["failures"] += 1
            out[failure_mode(log)] += 1
    return out


def hand_success(sums: dict) -> float:
    """Success of the rollouts in which the arm left the object standing until the hand closed on it."""
    fair = sums["rollouts"] - sums["tipped"]
    return (sums["rollouts"] - sums["failures"]) / fair if fair else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    args = ap.parse_args()
    total = {}
    for store in args.store:
        for f in sorted(pathlib.Path(store).glob(f"eval/*/*/seed*/{args.split}/episodes.jsonl")):
            sums = total.setdefault((f.parts[-5], f.parts[-4]), {"seeds": 0})
            sums["seeds"] += 1
            for k, v in count(f.parent).items():
                sums[k] = sums.get(k, 0) + v
    columns = ("seeds", "rollouts", "failures", *MODES)
    print("| data | method | " + " | ".join(columns) + " | success if not tipped |\n|" + " --- |" * (len(columns) + 3))
    for (data, method), sums in total.items():
        print(f"| {data} | {method} | " + " | ".join(str(sums[k]) for k in columns) + f" | {hand_success(sums):.2f} |")


if __name__ == "__main__":
    main()
