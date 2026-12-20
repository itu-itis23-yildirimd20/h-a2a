"""
Why does H-A2A's event head rarely switch? (no simulator, ~5 min for 5 checkpoints on the laptop GPU)

For each H-A2A checkpoint, on demonstration windows with the demonstration's b_{t-1}:
  1. label check: the labels the policy trains on (event_labels on the window) against an independent recomputation
     from the zarr's raw action array via the sampler indices (window_event_labels_np). They must agree exactly.
  2. how sure the head is: p_switch = 1 - p(k=0) on windows with and without a true switch
  3. threshold sweep: switch recall and false-switch rate if the head switched when p_switch > t,
     for t = 0.5 (decision without the oversampling correction, rho=1), 0.6, 0.7, 0.8 (the proposal's rule, rho=4)
  4. timing given a switch: is argmax over k>=1 the true k*? mean |k_hat - k*|
Split val = the held-out training episode (~131 windows); train = all training windows (does the head fit its own data?).

    python scripts/h_a2a/diagnose_event_head.py --ckpts il_outputs/tier1/bowl/h_a2a/seed*/checkpoints/30.ckpt
"""

import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "h_a2a"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7, 0.8)


@torch.no_grad()
def run(policy, cfg, ds, device, batch_size, freeze_fingers=False):
    from roboverse_learn.il.policies.h_a2a.labels import event_labels, window_event_labels_np

    n_obs, chunk = int(cfg.n_obs_steps), int(cfg.n_action_steps)
    fi = int(policy.finger_idx)
    N = len(ds)
    # independent labels straight from the zarr through the sampler's index table
    sampler = ds.sampler
    np_labels = window_event_labels_np(
        ds.replay_buffer["action"][:], sampler.indices, sequence_length=sampler.sequence_length,
        n_obs_steps=n_obs, chunk=chunk, finger_idx=fi,
    )
    out = {k: [] for k in ("k", "b_prev", "p_switch", "k_best", "mismatch")}
    for start in range(0, N, batch_size):
        valid = int(min(batch_size, N - start))
        idx = np.minimum(np.arange(start, start + batch_size), N - 1)
        batch = ds.postprocess(ds[idx], device)
        raw = batch["action"].clone()
        obs = {k: v.clone() for k, v in batch["obs"].items()}
        if freeze_fingers:  # copycat test: the measured fingers did not move during the observed history
            fd = list(policy.finger_dims)
            ap = obs["agent_pos"]
            ap[:, :n_obs, fd] = ap[:, :1, fd].expand(-1, n_obs, -1)
        nobs = policy.normalizer.normalize(obs)
        k_star, b_prev = event_labels(raw, n_obs_steps=n_obs, chunk=chunk, finger_idx=fi)
        _, _, head_in = policy._encode(nobs, b_prev)
        prob = torch.softmax(policy.gripper_net(head_in).float(), dim=-1)
        sl = slice(0, valid)
        out["k"].append(k_star[sl].cpu().numpy())
        out["b_prev"].append(b_prev[sl].cpu().numpy())
        out["p_switch"].append((1 - prob[sl, 0]).cpu().numpy())
        out["k_best"].append((prob[sl, 1:].argmax(dim=-1) + 1).cpu().numpy())
        out["mismatch"].append((k_star[sl].cpu().numpy() != np_labels["k_star"][start : start + valid]).astype(int)
                               + (b_prev[sl].cpu().numpy() != np_labels["b_prev"][start : start + valid]).astype(int))
    a = {k: np.concatenate(v) for k, v in out.items()}
    sw, nsw = a["k"] > 0, a["k"] == 0
    r = {
        "windows": int(N),
        "switch_windows": int(sw.sum()),
        "label_mismatches": int((a["mismatch"] > 0).sum()),
        "p_switch_on_switch_windows_mean": float(a["p_switch"][sw].mean()) if sw.any() else None,
        "p_switch_on_switch_windows_median": float(np.median(a["p_switch"][sw])) if sw.any() else None,
        "p_switch_on_no_switch_windows_mean": float(a["p_switch"][nsw].mean()),
        "k_best_correct_on_switch_windows": float((a["k_best"][sw] == a["k"][sw]).mean()) if sw.any() else None,
        "k_best_abs_err_on_switch_windows": float(np.abs(a["k_best"][sw] - a["k"][sw]).mean()) if sw.any() else None,
    }
    for name, m in (("close", sw & (a["b_prev"] == 0)), ("open", sw & (a["b_prev"] == 1))):
        r[f"p_switch_mean_{name}_windows"] = float(a["p_switch"][m].mean()) if m.any() else None
        r[f"n_{name}_windows"] = int(m.sum())
    for t in THRESHOLDS:
        r[f"recall@{t}"] = float((a["p_switch"][sw] > t).mean()) if sw.any() else None
        r[f"false_switch@{t}"] = float((a["p_switch"][nsw] > t).mean())
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "train"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default="eval_outputs/tier1/bowl/diagnose_event_head.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--freeze_fingers", action="store_true",
                    help="copycat test: replace the measured finger history by its first value (no movement)")
    args = ap.parse_args()
    os.chdir(ROOT)
    import diagnose_heldout as D

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    results, cache = [], {}
    for ck in args.ckpts:
        policy, cfg = D.load_policy(ck, device)
        if not hasattr(policy, "gripper_net") or getattr(policy, "gripper_head", None) != "event":
            print(f"skip {ck}: not an event-head H-A2A checkpoint")
            continue
        seed = int(cfg.train_config.training_params.seed)
        for split in args.splits:
            key = (str(cfg.dataset_config.zarr_path), split)
            if key not in cache:
                cache[key] = D.make_dataset(cfg, split, args.batch_size)
            r = {"ckpt": ck, "seed": seed, "split": split, "freeze_fingers": args.freeze_fingers,
                 **run(policy, cfg, cache[key], device, args.batch_size, args.freeze_fingers)}
            results.append(r)
            f = lambda v: " - " if v is None else f"{v:.2f}"  # noqa: E731
            print(f"seed{seed} {split:5s} | windows {r['windows']} switch {r['switch_windows']} | label mismatches {r['label_mismatches']} | "
                  f"p_switch on switch windows mean {f(r['p_switch_on_switch_windows_mean'])} (close {f(r['p_switch_mean_close_windows'])}, "
                  f"open {f(r['p_switch_mean_open_windows'])}), on others {f(r['p_switch_on_no_switch_windows_mean'])} | "
                  + " ".join(f"recall@{t} {f(r[f'recall@{t}'])}/false {f(r[f'false_switch@{t}'])}" for t in THRESHOLDS)
                  + f" | k given switch: correct {f(r['k_best_correct_on_switch_windows'])} |err| {f(r['k_best_abs_err_on_switch_windows'])}",
                  flush=True)
        del policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("\nmean over seeds")
    for split in args.splits:
        rs = [r for r in results if r["split"] == split]
        if not rs:
            continue
        keys = ["label_mismatches", "p_switch_on_switch_windows_mean", "p_switch_on_no_switch_windows_mean"] + \
               [f"recall@{t}" for t in THRESHOLDS] + [f"false_switch@{t}" for t in THRESHOLDS] + ["k_best_correct_on_switch_windows"]
        print(f"{split:5s}: " + " | ".join(f"{k} {np.mean([r[k] for r in rs if r[k] is not None]):.3f}" for k in keys))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
