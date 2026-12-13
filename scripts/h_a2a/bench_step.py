"""
Where does a training step spend its time? Separates data loading from the GPU step and
measures peak GPU memory for several batch sizes (fp16 autocast, as in training).

    python scripts/h_a2a/bench_step.py --zarr <data_policy/...zarr> [--policy h_a2a] [--batch_sizes 32 16 8]
"""

import argparse
import pathlib
import time

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import hydra as hydra_mod
from roboverse_learn.il.runners.default_runner import create_dataloader

CONFIG_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "roboverse_learn" / "il" / "configs")
OmegaConf.register_new_resolver("eval", eval, replace=True)


def gb(x):
    return f"{x / 2**30:.2f} GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zarr", required=True)
    ap.add_argument("--policy", default="h_a2a")
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[32, 16, 8])
    ap.add_argument("--steps", type=int, default=6)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU {torch.cuda.get_device_name(0)} | total {gb(total)} | free before {gb(free)}")
    torch.backends.cudnn.benchmark = True

    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="default_runner", overrides=[f"policy_config={args.policy}", f"dataset_config.zarr_path={args.zarr}"])

    t = time.time()
    dataset = hydra_mod.utils.instantiate(cfg.dataset_config)
    print(f"dataset load {time.time() - t:.1f} s, windows {len(dataset)}")
    normalizer = dataset.get_normalizer()

    for bs in args.batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = hydra_mod.utils.instantiate(cfg.policy_config)
        model.set_normalizer(normalizer)
        model.to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        dataset.batch_size = bs
        dataset.buffers = {
            k: __import__("numpy").zeros((bs, dataset.sampler.sequence_length, *v.shape[1:]), dtype=v.dtype)
            for k, v in dataset.sampler.replay_buffer.items()
        }
        dataset.buffers_torch = {k: torch.from_numpy(v) for k, v in dataset.buffers.items()}
        loader = create_dataloader(dataset, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, persistent_workers=False)
        it = iter(loader)

        t_data, t_gpu = [], []
        for step in range(args.steps):
            t0 = time.time()
            batch = dataset.postprocess(next(it), dev)
            torch.cuda.synchronize()
            t1 = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model.compute_loss(batch)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t2 = time.time()
            if step > 0:  # first step includes cudnn autotuning
                t_data.append(t1 - t0)
                t_gpu.append(t2 - t1)
        peak = torch.cuda.max_memory_reserved()
        mean = lambda v: sum(v) / len(v)
        step_t = mean(t_data) + mean(t_gpu)
        print(
            f"batch {bs:>3}: data {mean(t_data):.3f} s | gpu step {mean(t_gpu):.3f} s | total {step_t:.3f} s/step "
            f"| {bs / step_t:.1f} samples/s | peak reserved {gb(peak)} of {gb(total)}"
            + ("  <-- exceeds VRAM: spills to shared memory" if peak > total * 0.95 else "")
        )
        del model, opt, loader, it, batch, loss
    print("reference (proposal pilot, Colab T4, batch 32): 1.09 s fp32, 0.61 s fp16 per step")


if __name__ == "__main__":
    main()
