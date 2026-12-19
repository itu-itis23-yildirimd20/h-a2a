"""
Offline diagnostic (no simulator): what does each checkpoint predict on demonstration windows?

For every checkpoint and every window of the chosen split (val = the held-out training episode, train = the
training windows), the policy predicts the next 8 actions open-loop from the demonstration's own observations.
H-A2A gets the demonstration's previous gripper command b_{t-1} (gripper_cmd_prev), as in training.

Reported per checkpoint:
  loss_total, gripper_loss (event CE or BCE), loss_arm = total - lambda_g * gripper_loss   (training loss on these windows)
  arm_mae_rad         mean |predicted - demonstrated| arm joint target over the 8 future steps (radians)
  grip_step_acc       per-step agreement of the binary gripper command (finger target < 0.02 = closed)
  event_acc           predicted switch step k_hat == true k* (0 = no switch), derived the same way for every method
  switch_recall       windows with a true switch where some switch was predicted
  false_switch_rate   windows without a true switch where a switch was predicted
  timing_abs_err      |k_hat - k*| over windows where both have a switch (control steps)
For A2A the binary command is its continuous finger output thresholded at 0.02 (what A2A-Th executes).

    python scripts/h_a2a/diagnose_heldout.py --ckpts il_outputs/tier1/bowl/*/seed*/checkpoints/30.ckpt \
        --split val --out eval_outputs/tier1/bowl/diagnose_val.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

FINGER_THRESHOLD = 0.02


def k_from_chunk(b_chunk: torch.Tensor, b_prev: torch.Tensor) -> torch.Tensor:
    """First step (1-based) where the binary chunk differs from b_prev; 0 = no switch. Matches labels.event_labels."""
    diff = b_chunk != b_prev[:, None]
    any_ = diff.any(dim=1)
    first = diff.float().argmax(dim=1) + 1
    return torch.where(any_, first, torch.zeros_like(first))


def load_policy(ckpt, device):
    import dill
    import hydra
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    payload = torch.load(open(ckpt, "rb"), pickle_module=dill, map_location="cpu")
    cfg = copy.deepcopy(payload["cfg"])
    OmegaConf.set_struct(cfg, False)
    key = "ema_model" if cfg.train_config.training_params.use_ema else "model"
    policy = hydra.utils.instantiate(cfg.policy_config)
    policy.load_state_dict(payload["state_dicts"][key])
    del payload
    return policy.to(device).eval(), cfg


def make_dataset(cfg, split, batch_size):
    import hydra

    dcfg = copy.deepcopy(cfg.dataset_config)
    dcfg.batch_size = batch_size
    ds = hydra.utils.instantiate(dcfg)
    return ds.get_validation_dataset() if split == "val" else ds


@torch.no_grad()
def diagnose(policy, cfg, ds, device, batch_size, max_windows=None):
    from roboverse_learn.il.policies.h_a2a.labels import binarize, event_labels

    n_obs, chunk = int(cfg.n_obs_steps), int(cfg.n_action_steps)
    fs = n_obs - 1
    finger_dims = list(cfg.policy_config.get("finger_dims", [0, 1]))
    fi = finger_dims[0]
    arm_dims = [i for i in range(int(cfg.shape_meta.action.shape[0])) if i not in finger_dims]
    is_h = hasattr(policy, "gripper_head")
    lam = float(cfg.policy_config.get("lambda_g", 0.0) or 0.0)

    N = len(ds) if max_windows is None else min(len(ds), max_windows)
    acc = {k: [] for k in ("loss", "gloss", "arm_abs", "step_agree", "k_true", "k_hat")}
    t0 = time.time()
    for start in range(0, N, batch_size):
        idx = np.arange(start, start + batch_size)
        valid = int(min(batch_size, N - start))
        idx = np.minimum(idx, N - 1)  # the batch path needs a full batch: pad with the last window
        batch = ds.postprocess(ds[idx], device)
        batch = {"obs": {k: v.clone() for k, v in batch["obs"].items()}, "action": batch["action"].clone()}
        raw = batch["action"]
        k_true, b_prev = event_labels(raw, n_obs_steps=n_obs, chunk=chunk, finger_idx=fi)

        loss = policy.compute_loss(batch)
        gl = getattr(policy, "last_metrics", {}).get("gripper_loss", float("nan")) if is_h else float("nan")

        obs = {k: v[:, :n_obs] for k, v in batch["obs"].items()}
        if is_h:
            obs["gripper_cmd_prev"] = b_prev
            policy.reset()
        pred = policy.predict_action(obs)["action"].float()  # (B, chunk, 9)
        gt = raw[:, fs : fs + chunk].float()
        b_true = binarize(gt[..., fi]).long()
        b_hat = (pred[..., fi] < FINGER_THRESHOLD).long()
        k_hat = k_from_chunk(b_hat, b_prev.long())

        sl = slice(0, valid)
        acc["loss"].append(np.full(valid, float(loss)))
        acc["gloss"].append(np.full(valid, gl))
        acc["arm_abs"].append((pred[sl][..., arm_dims] - gt[sl][..., arm_dims]).abs().mean(dim=(1, 2)).cpu().numpy())
        acc["step_agree"].append((b_hat[sl] == b_true[sl]).float().mean(dim=1).cpu().numpy())
        acc["k_true"].append(k_true[sl].cpu().numpy())
        acc["k_hat"].append(k_hat[sl].cpu().numpy())
    a = {k: np.concatenate(v) for k, v in acc.items()}
    kt, kh = a["k_true"], a["k_hat"]
    sw, nsw = kt > 0, kt == 0
    both = sw & (kh > 0)
    out = {
        "windows": int(N),
        "switch_windows": int(sw.sum()),
        "loss_total": float(a["loss"].mean()),
        "gripper_loss": float(np.nanmean(a["gloss"])) if is_h else None,
        "loss_arm": float(a["loss"].mean() - lam * np.nanmean(a["gloss"])) if is_h else float(a["loss"].mean()),
        "arm_mae_rad": float(a["arm_abs"].mean()),
        "grip_step_acc": float(a["step_agree"].mean()),
        "event_acc": float((kt == kh).mean()),
        "event_acc_switch": float((kt[sw] == kh[sw]).mean()) if sw.any() else None,
        "switch_recall": float((kh[sw] > 0).mean()) if sw.any() else None,
        "false_switch_rate": float((kh[nsw] > 0).mean()) if nsw.any() else None,
        "timing_abs_err": float(np.abs(kt[both] - kh[both]).mean()) if both.any() else None,
        "timing_signed_err": float((kh[both] - kt[both]).mean()) if both.any() else None,
        "seconds": round(time.time() - t0, 1),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--split", choices=["val", "train"], default="val")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_windows", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.chdir(ROOT)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    results, ds_cache = [], {}
    for ck in args.ckpts:
        policy, cfg = load_policy(ck, device)
        zkey = (str(cfg.dataset_config.zarr_path), args.split)
        if zkey not in ds_cache:
            ds_cache[zkey] = make_dataset(cfg, args.split, args.batch_size)
        r = diagnose(policy, cfg, ds_cache[zkey], device, args.batch_size, args.max_windows)
        r = {"ckpt": ck, "policy": str(cfg.get("policy_name", "")), "seed": int(cfg.train_config.training_params.seed), **r}
        results.append(r)
        fmt = lambda v: "  -  " if v is None else f"{v:.3f}"  # noqa: E731
        print(f"{r['policy']:>8s} seed{r['seed']} | windows {r['windows']} (switch {r['switch_windows']}) | "
              f"loss {r['loss_total']:.3f} arm {r['loss_arm']:.3f} grip {fmt(r['gripper_loss'])} | arm MAE {r['arm_mae_rad']:.4f} rad | "
              f"grip step acc {r['grip_step_acc']:.3f} event acc {r['event_acc']:.3f} switch acc {fmt(r['event_acc_switch'])} "
              f"recall {fmt(r['switch_recall'])} false {fmt(r['false_switch_rate'])} timing |err| {fmt(r['timing_abs_err'])}", flush=True)
        del policy
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    by = {}
    for r in results:
        by.setdefault(r["policy"], []).append(r)
    print("\nmean over seeds")
    for p, rs in by.items():
        keys = ["loss_arm", "gripper_loss", "arm_mae_rad", "grip_step_acc", "event_acc", "event_acc_switch", "switch_recall", "false_switch_rate", "timing_abs_err"]
        line = []
        for k in keys:
            v = [r[k] for r in rs if r[k] is not None]
            line.append(f"{k} {np.mean(v):.3f}" if v else f"{k} -")
        print(f"{p:>8s} (n={len(rs)}): " + " | ".join(line))
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
