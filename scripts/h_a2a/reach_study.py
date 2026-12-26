"""
Does the hand go where the object is? The place where the hand first closes on the object, against the place where the object starts:

    python scripts/h_a2a/reach_study.py --store <folder> [<folder> ...] --split test    rollouts of evaluate_task.py
    python scripts/h_a2a/reach_study.py --task stove_pan_firm                            demonstrations and rollouts of state_study.py

    follow       share of the object's shift that the hand makes too: 1 = the hand goes where the object is, 0 = always to the same
                 place. Least squares over all episodes, both horizontal axes together, 95% interval from resampled episodes
    off          horizontal distance between the hand and its usual place at the object, in cm: median, 90% of the episodes
    success      by that distance: under 1 cm, 1 to 2 cm, more
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from failure_modes import episodes, grasp_step

BASE = {"stack_cube": (-0.615, 0.0, 0.0)}  # where the robot stands; all LIBERO tasks: (-0.66, 0, 0.012)
# modified DH parameters of the Franka arm; the point between the finger joints lies 0.107 + 0.0584 m behind joint 7
DH = [(0, 0.333, 0), (0, 0, -90), (0, 0.316, 90), (0.0825, 0, 90), (-0.0825, 0.384, -90), (0, 0, 90), (0.088, 0, 90)]
HAND = 0.107 + 0.0584


def hand_position(q, base=(-0.66, 0.0, 0.012)) -> np.ndarray:
    """(T, 9) joints, fingers first -> (T, 3) point between the fingers: "grip" in the image evaluation, which logs it one step later."""
    T = np.tile(np.eye(4), (len(q), 1, 1))
    for (a, d, alpha), angle in zip(DH, np.asarray(q, float)[:, 2:].T):
        c, s, ca, sa = np.cos(angle), np.sin(angle), np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
        zero, one = np.zeros_like(c), np.ones_like(c)
        T = T @ np.stack([c, -s, zero, a * one, s * ca, c * ca, -sa * one, -d * sa * one, s * sa, c * sa, ca * one, d * ca * one, zero, zero, zero, one], 1).reshape(-1, 4, 4)
    return (T @ np.array([0, 0, HAND, 1.0]))[:, :3] + np.asarray(base)


def grasp(cmd, grip, thing, target):
    """(start of the object, hand when it first closes on the object), both horizontal and in cm; None if it never does."""
    step = grasp_step({"cmd": cmd, "grip": grip, "poses": np.stack([thing, target], 1)}, 0, 1)
    return None if step == len(cmd) else (100 * thing[0, :2], 100 * grip[step, :2])


def follow(start, hand) -> float:
    x, y = start - start.mean(0), hand - hand.mean(0)
    return float((x * y).sum() / (x * x).sum())


def row(pairs, success=None, resamples=2000) -> str:
    """One line of the table. pairs: results of grasp(), success: one truth value per pair."""
    n = len(pairs)
    keep = [i for i, p in enumerate(pairs) if p is not None]
    start, hand = (np.array([pairs[i][k] for i in keep]) for k in (0, 1))
    rng = np.random.default_rng(0)
    low, high = np.percentile([follow(start[i], hand[i]) for i in rng.integers(0, len(keep), (resamples, len(keep)))], [2.5, 97.5])
    off = np.linalg.norm(hand - start - np.median(hand - start, 0), axis=1)
    cells = [str(n), str(n - len(keep)), f"{follow(start, hand):.2f} ({low:.2f} to {high:.2f})", f"{np.median(off):.1f}, {np.percentile(off, 90):.1f}"]
    for a, b in ((0, 1), (1, 2), (2, np.inf)):
        here = (off >= a) & (off < b)
        cells.append(f"{np.asarray(success, float)[keep][here].mean():.2f} ({here.sum()})" if success is not None and here.any() else "")
    return " | ".join(cells)


def stored_runs(stores, split):
    """{(data, method): (pairs, successes)} over the seeds of every results folder."""
    out = {}
    for store in stores:
        for f in sorted(pathlib.Path(store).glob(f"eval/*/*/seed*/{split}/episodes.jsonl")):
            ok = {r["episode"]: r["success_release_aware"] for r in map(json.loads, open(f))}
            pairs, success = out.setdefault((f.parts[-5], f.parts[-4]), ([], []))
            for number, log in episodes(f.parent):
                pairs.append(grasp(log["cmd"], log["grip"], log["bowl"], log["plate"]))
                success.append(ok[number])
    return out


def quick_runs(task):
    """The same from the demonstrations and rollouts of state_study.py; the hand comes from the joints."""
    from state_study import OUT

    base = next((b for k, b in BASE.items() if task.startswith(k)), (-0.66, 0.0, 0.012))

    def pairs_of(q, objects, cmd, ends):
        target = objects.shape[1] // 2 if task.startswith("stack_cube") else 7  # first column of the target's position
        for a, b in zip([0, *ends[:-1]], ends):
            yield grasp(cmd[a:b], hand_position(q[a:b], base), objects[a:b, :3], objects[a:b, target : target + 3])

    out = {}
    for f in sorted((OUT / "data").glob(f"{task}_motion*.npz")):
        d = np.load(f)
        out[("demonstrations", f.stem)] = (list(pairs_of(d["state"], d["objects"], d["action"], d["ends"])), None)
    for f in sorted((OUT / "dev" / task).glob("*.json")):
        res = json.loads(f.read_text())
        for mode, r in res.items():
            log = OUT / "logs" / "dev" / task / f"{f.stem}__{mode}.npz"
            if isinstance(r, dict) and log.exists():
                d = np.load(log)
                pairs, success = out.setdefault((f.stem.split("__")[0], mode), ([], []))
                pairs += pairs_of(d["q"], d["obj"], d["cmd"], d["ends"])
                success += r["per_episode"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", nargs="+", default=[])
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--task", help="also the demonstrations and dev rollouts of state_study.py on this task")
    args = ap.parse_args()
    print("| data | method | episodes | no grasp | follow | off (cm) | success, off < 1 cm | 1 to 2 cm | more |\n|" + " --- |" * 9)
    for (data, method), (pairs, success) in [*stored_runs(args.store, args.split).items(), *(quick_runs(args.task).items() if args.task else [])]:
        print(f"| {data} | {method} | {row(pairs, success)} |")


if __name__ == "__main__":
    main()
