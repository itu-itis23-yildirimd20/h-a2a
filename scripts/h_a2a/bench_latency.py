"""
Inference time per policy call (criterion c: H-A2A within 10% of A2A on the same GPU). Run it alone, nothing else on the GPU.

Each checkpoint predicts one chunk from a real observation window (8 RGB frames + 8 joint vectors, batch 1), as in a
rollout. Warm-up calls first, then --calls timed calls with CUDA synchronisation. Checkpoints are interleaved
(A, B, A, B, ...) in --rounds rounds so that clock or temperature drift hits both methods alike.

    python scripts/h_a2a/bench_latency.py --ckpts il_outputs/tier1/bowl/a2a/seed0/checkpoints/30.ckpt \
        il_outputs/tier1/bowl/h_a2a/seed0/checkpoints/30.ckpt
"""

import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "h_a2a"))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", default="eval_outputs/tier1/bowl/latency.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.chdir(ROOT)
    import diagnose_heldout as D

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    policies = []
    for ck in args.ckpts:
        p, cfg = D.load_policy(ck, device)
        policies.append((ck, str(cfg.get("policy_name", "")), int(cfg.train_config.training_params.seed), p, cfg))
    cfg = policies[0][4]
    ds = D.make_dataset(cfg, "val", 1)
    n_obs = int(cfg.n_obs_steps)
    batch = ds.postprocess(ds[np.array([min(40, len(ds) - 1)])], device)
    obs = {k: v[:, :n_obs].clone() for k, v in batch["obs"].items()}

    times = {i: [] for i in range(len(policies))}
    with torch.no_grad():
        for i, (_, _, _, p, _) in enumerate(policies):
            for _ in range(args.warmup):
                if hasattr(p, "reset"):
                    p.reset()
                p.predict_action(dict(obs))
        sync()
        per_round = max(1, args.calls // args.rounds)
        for _ in range(args.rounds):
            for i, (_, _, _, p, _) in enumerate(policies):
                for _ in range(per_round):
                    if hasattr(p, "reset"):
                        p.reset()
                    sync()
                    t0 = time.perf_counter()
                    p.predict_action(dict(obs))
                    sync()
                    times[i].append((time.perf_counter() - t0) * 1e3)
    res = []
    for i, (ck, name, seed, _, _) in enumerate(policies):
        t = np.array(times[i])
        r = {"ckpt": ck, "policy": name, "seed": seed, "calls": int(len(t)), "median_ms": float(np.median(t)),
             "mean_ms": float(t.mean()), "p90_ms": float(np.percentile(t, 90))}
        res.append(r)
        print(f"{name:>8s} seed{seed}: median {r['median_ms']:.2f} ms  mean {r['mean_ms']:.2f}  p90 {r['p90_ms']:.2f}  ({r['calls']} calls)")
    if len(res) >= 2:
        base = res[0]["median_ms"]
        for r in res[1:]:
            print(f"{r['policy']} / {res[0]['policy']} median ratio: {r['median_ms'] / base:.3f} "
                  f"({(r['median_ms'] / base - 1) * 100:+.1f}%; criterion c: at most +10%)")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"device": gpu, "results": res}, fh, indent=2)
    print(f"device {gpu}; wrote {args.out}")


if __name__ == "__main__":
    main()
