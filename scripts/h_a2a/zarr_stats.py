"""
Gripper-event statistics of a training zarr, over the windows the TRAIN loader samples
(same horizon/padding as default_runner.yaml, last episode held out as in the released code).

    python scripts/h_a2a/zarr_stats.py data_policy/<name>.zarr [--rho 4]
"""

import argparse

import numpy as np
import zarr

from roboverse_learn.il.policies.h_a2a.labels import (
    FINGER_IDX,
    event_statistics,
    oversampling_probs,
    window_event_labels_np,
)
from roboverse_learn.il.utils.sampler import create_indices, get_val_mask

HORIZON, N_OBS, CHUNK = 16, 8, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zarr_path")
    ap.add_argument("--rho", type=float, default=4.0)
    ap.add_argument("--val_ratio", type=float, default=0.02)
    args = ap.parse_args()

    root = zarr.open(args.zarr_path, mode="r")
    action = root["data"]["action"][:]
    state = root["data"]["state"][:]
    ends = root["meta"]["episode_ends"][:]
    cam = root["data"]["head_camera"]
    lengths = np.diff(np.concatenate([[0], ends]))
    print(f"episodes {len(ends)} | frames {len(action)} | length min/median/max {lengths.min()}/{int(np.median(lengths))}/{lengths.max()}")
    print(f"action {action.shape} state {state.shape} head_camera {cam.shape} {cam.dtype}")
    f = action[:, FINGER_IDX]
    print(f"finger target (idx {FINGER_IDX}): min {f.min():.4f} max {f.max():.4f} | share of frames closed (<0.02) {np.mean(f < 0.02):.3f}")
    print(f"share of finger targets strictly between 0.005 and 0.035: {np.mean((f > 0.005) & (f < 0.035)):.3f}")

    val_mask = get_val_mask(n_episodes=len(ends), val_ratio=args.val_ratio, seed=42)
    train_mask = ~val_mask
    print(f"train episodes {int(train_mask.sum())}, val episodes {int(val_mask.sum())}")
    indices = create_indices(
        ends, sequence_length=HORIZON, pad_before=N_OBS - 1, pad_after=CHUNK - 1, episode_mask=train_mask
    )
    labels = window_event_labels_np(action, indices, sequence_length=HORIZON, n_obs_steps=N_OBS, chunk=CHUNK)
    stats = event_statistics(labels, chunk=CHUNK)
    sw = labels["k_star"] > 0
    probs = oversampling_probs(sw, args.rho)

    print(f"\ntrain windows {int(stats['n_windows'])}")
    print(f"windows WITHOUT a switch: {stats['frac_no_switch']:.3f}   (proposal: 0.88 Bowl, 0.97 Stack)")
    print(f"windows with a close {stats['frac_close']:.3f} | with a release {stats['frac_open']:.3f} | >1 switch {stats['frac_multi_switch']:.3f}")
    print("k* histogram: " + "  ".join(f"{k}:{int(stats[f'k={k}'])}" for k in range(CHUNK + 1)))
    print(f"switch share per batch: uniform {sw.mean():.3f} -> rho={args.rho:g} {probs[sw].sum():.3f}")


if __name__ == "__main__":
    main()
