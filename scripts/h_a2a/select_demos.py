"""
Pick the demonstrations to train on from a collect_demo.py success folder.

For every demo it reports the length and the gripper events of the COMMANDED first finger
(b_t = target < 0.02, RoboVerse order: fingers at indices 0 and 1). With --require release,
only demos that close and later open again are kept (proposal: 34 of the 39 Pick-Place Bowl
replays release the bowl).

    python scripts/h_a2a/select_demos.py --demo_dir <.../robot-franka/success> --require release \
        --out logs/bowl_release_demos.txt
"""

import argparse
import json
import pathlib

import numpy as np

FINGER_IDX = 0
THRESHOLD = 0.02
MEASURED_OPEN = 0.015  # release-aware success: both measured fingers >= 0.015


def gripper_events(meta):
    target = np.asarray(meta["joint_qpos_target"], dtype=np.float64)
    measured = np.asarray(meta["joint_qpos"], dtype=np.float64)
    b = (target[:, FINGER_IDX] < THRESHOLD).astype(int)
    changes = np.flatnonzero(np.diff(b)) + 1  # step where the command changes
    closes = [int(t) for t in changes if b[t] == 1]
    opens = [int(t) for t in changes if b[t] == 0]
    first_close = closes[0] if closes else None
    release = next((t for t in opens if first_close is not None and t > first_close), None)
    end_open = bool(np.all(measured[-1, :2] >= MEASURED_OPEN))
    return {
        "T": len(b),
        "closes": closes,
        "opens": opens,
        "first_close": first_close,
        "release": release,
        "end_measured_open": end_open,
        "min_closed_target": float(target[:, FINGER_IDX].min()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo_dir", required=True)
    ap.add_argument("--require", choices=["none", "close", "release"], default="release")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    demo_dir = pathlib.Path(args.demo_dir)
    demos = sorted(p for p in demo_dir.glob("demo_*") if (p / "metadata.json").is_file())
    keep, rows = [], []
    for p in demos:
        idx = int(p.name.split("_")[1])
        ev = gripper_events(json.loads((p / "metadata.json").read_text(encoding="utf-8")))
        ok = {
            "none": True,
            "close": ev["first_close"] is not None,
            "release": ev["release"] is not None,
        }[args.require]
        rows.append((idx, ev, ok))
        if ok:
            keep.append(idx)

    print(f"{'demo':>5} {'T':>4} {'close@':>7} {'release@':>9} {'#switch':>8} {'end open':>9} {'min tgt':>8}  keep")
    for idx, ev, ok in rows:
        n_sw = len(ev["closes"]) + len(ev["opens"])
        print(
            f"{idx:>5} {ev['T']:>4} {str(ev['first_close']):>7} {str(ev['release']):>9} {n_sw:>8} "
            f"{str(ev['end_measured_open']):>9} {ev['min_closed_target']:>8.4f}  {'yes' if ok else '-'}"
        )
    n_close = sum(r[1]["first_close"] is not None for r in rows)
    n_rel = sum(r[1]["release"] is not None for r in rows)
    n_multi = sum(len(r[1]["closes"]) > 1 for r in rows)
    print(f"\n{len(rows)} demos | close: {n_close} | close then release: {n_rel} | re-grasp (>1 close): {n_multi}")
    print(f"kept ({args.require}): {len(keep)}")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(" ".join(map(str, keep)) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
