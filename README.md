# H-A2A: Event-Timed Gripper Prediction for Action-to-Action Flow Matching

YZV406E Robotics (ITU, fall 2026) group project. Proposal: [`docs/h_a2a/proposal.pdf`](docs/h_a2a/proposal.pdf)
("When to Switch? Event-Timed Gripper Prediction for Action-to-Action Flow Matching Policies").

This repository is a fork of the released A2A code ([JIAjindou/A2A_Flow_Matching](https://github.com/JIAjindou/A2A_Flow_Matching),
Apache-2.0, built on RoboVerse). The original README is kept as [`README_A2A.md`](README_A2A.md).
Everything we added or changed is listed under [What is in this repo](#what-is-in-this-repo).

> Working with Claude Code? Read [`CLAUDE.md`](CLAUDE.md) too: it holds the fixed protocol decisions, the environment
> pitfalls we hit and the conventions to keep.

## The idea in one paragraph

A2A generates the next 8 actions by flowing from a latent of the last 8 measured joint positions, so the past is the
starting point of the future. That works for the 7 arm joints, which change a little at every step. The gripper is a
switch: in 87.8% of Pick-Place Bowl training windows it does not change at all, so "copy the past" is almost always
right and the rare grasp or release comes late, never, or half-closed. **H-A2A** keeps A2A's flow for the arm only
(its condition extended with the last gripper command b_{t-1}) and replaces the gripper with an event head that
predicts k ∈ {0,…,8}: 0 = no switch in the chunk, k = the chunk step of the first switch. The fingers then flip exactly
once, fully, at k. Switch windows are sampled ρ = 4 times more often in training, and the decision threshold
ρ/(1+ρ) = 0.8 undoes the prior shift this causes.

## Status (2026-12-13)

| Stage | State | Numbers |
| --- | --- | --- |
| Method code (labels, oversampling, H-A2A policy, variants) | done, 53 tests pass | `tests/` |
| Environment on WSL2 + RTX 4050 6 GB | done | MuJoCo 3.5.0, dm-control 1.0.37, fp16 |
| Pick-Place Bowl data | done | 50 demos → 39 replay → 34 release; 87.8% of windows have no switch (proposal: 88%) |
| Smoke test (train → checkpoint → sim rollouts) | passed | A2A and H-A2A, ~15 ms per policy call |
| **Tier 1 training, Pick-Place Bowl** | **done** | A2A and H-A2A × seeds 0–4, 30 epochs, 4,110 optimizer steps each, ~72 min/run |
| Tier 1 evaluation | **not started** | needs the evaluation protocol (next step) |
| Stack Cube, Open Drawer data | not started | |
| Tier 2 | not started | |

### Results so far (training only, no task success yet)

All 10 runs finished without errors. Checkpoints (≈555 MB each) are in `il_outputs/tier1/bowl/<a2a|h_a2a>/seed<k>/checkpoints/30.ckpt`
on the machine that trained them; they are not in git.

| | train loss epoch 0 → 29 | held-out-episode val loss, epochs 0/5/…/25 |
| --- | --- | --- |
| A2A (5 seeds) | 0.82–0.89 → 0.018–0.020 | 0.39–0.44 → 0.05 → … → 0.026 (falls steadily) |
| H-A2A (5 seeds) | 2.31–2.40 → 0.015–0.016 | 1.01–1.08 → **0.45–0.61 at epoch 5** → 0.89–1.35 at epoch 25 (rises) |

The two losses are not comparable (H-A2A's includes the event cross-entropy). What matters: **H-A2A's validation loss
rises after epoch 5 while its training loss keeps falling**. The validation set is a single held-out episode (~130
windows, ~16 with a switch), so one confidently wrong switch step costs a lot of cross-entropy; the event head is
probably over-confident rather than useless. The protocol fixes the final epoch (no checkpoint selection), so this is
reported, not tuned. The first thing the evaluation should do is split the held-out loss into arm and event parts and
report event accuracy / switch-time error; the rollouts then decide.

## Setup (WSL2 Ubuntu, NVIDIA GPU)

Linux or WSL2 only: the scripts are bash and headless rendering uses EGL.

```bash
sudo apt update && sudo apt install -y libegl1 libgl1 libosmesa6 ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
uv venv ~/venvs/h-a2a --python 3.10 && source ~/venvs/h-a2a/bin/activate
cd <repo>
uv pip install -e ".[mujoco]"
uv pip install -r roboverse_learn/il/policies/a2a/requirements.txt
uv pip install -r requirements-h_a2a.txt        # pins that matter, see the file
uv pip install --upgrade hydra-core
python -m pytest tests -q                         # 53 passed
```

Pitfalls we hit (all fixed in code or pinned):

- `dm_control` must match MuJoCo: MuJoCo 3.5.0 ↔ `dm-control==1.0.37`. Newer dm_control writes `class=` on
  `<texture>` and MuJoCo 3.5.0 refuses the model.
- If ROS (or anything else) puts Python packages on `PYTHONPATH`, run `unset PYTHONPATH` in the venv
  (`echo 'unset PYTHONPATH' >> ~/venvs/h-a2a/bin/activate`). All our scripts do it themselves.
- `MUJOCO_GL=egl`. An `EGLError` printed when Python exits is harmless.
- `No module named 'OpenGL_accelerate'` in logs is an INFO message, harmless.
- Newer `diffusers` no longer re-exports `Optional/Optimizer/Union`: fixed in `utils/lr_scheduler.py`.
- Run scripts from the repo root; they set `PYTHONPATH=$(pwd)` themselves.

## Reproduce the Pick-Place Bowl data (~25 min)

Data is not in git (`roboverse_demo/`, `data_policy/` are ignored). Either copy the zarr from a teammate, or:

```bash
mkdir -p logs
bash scripts/h_a2a/collect_bowl.sh    2>&1 | tee logs/collect_bowl.log      # expect success 39, failed 11
bash scripts/h_a2a/build_bowl_zarr.sh 2>&1 | tee logs/build_bowl_zarr.log   # expect 34 demos, no-switch 0.878
```

The first run downloads RoboVerse assets from Hugging Face. "Demo N failed too many times" lines are replays that do
not reach the goal: expected, 11 of 50.

## Train

```bash
bash scripts/h_a2a/smoke_test.sh 2>&1 | tee logs/smoke_test.log              # ~10 min, both methods, 2 rollouts each
bash scripts/h_a2a/train_tier1_bowl.sh 2>&1 | tee -a logs/tier1_bowl_queue.log  # A2A, H-A2A x seeds 0-4
```

- `train_config=laptop_6gb` (used by the scripts): micro-batches of 8 × 4 gradient accumulation = the released batch
  32 and 250 optimizer steps per epoch. Batch 32 needs ≈11.5 GB with fp16; on a 6 GB card it spills to shared memory
  and runs 5–6× slower. On a ≥16 GB GPU, `train_config=default_train` gives the same optimization.
- `train_tier1_bowl.sh` runs a 1-minute preflight, then the queue; finished runs are skipped, so re-running resumes.
  `SEEDS="5 6" POLICIES="h_a2a" bash scripts/h_a2a/train_tier1_bowl.sh` overrides the queue.
- Any policy by name: `policy_name=<config> python roboverse_learn/il/train.py --config-name=default_runner.yaml train_config=laptop_6gb ...`
  (see `scripts/h_a2a/train_tier1_bowl.sh` for the full argument list).
- `python scripts/h_a2a/bench_step.py --zarr <zarr>` shows data vs GPU time and peak memory per batch size.

## Conventions that must not change

- **Action/state layout (RoboVerse joint_pos):** joints sorted by name →
  `[finger1, finger2, joint1, …, joint7]`. Fingers are indices **0–1**, arm 2–8 (`finger_dims: [0, 1]` in
  `h_a2a.yaml`). The proposal writes the arm first; the data does not.
- b_t = 1 (closed) iff the commanded first finger < 0.02 (open 0.04, closed 0; human demos close to ≈0.005).
  Labels always come from UNNORMALIZED actions.
- Fixed before any evaluation: λ_g = 1, ρ = 4, 30 epochs, final epoch (no checkpoint selection), all 8 actions of
  a chunk executed, A2A's 6 integration steps, fp16 for all methods, A2A-BCE threshold 0.5, A2A-Noise ε = 0.02 without
  minibatch OT, A2A-Mask ε = 0.02 on the arm only.
- Seeds 0–4 for the five-seed comparisons. Both methods of a seed train on the same GPU type; latency is measured on
  one machine.
- Do not edit training code (policy, runner, configs) while a training queue is running: every queued run imports the
  code on disk when it starts.

## What is in this repo

| Path | What |
| --- | --- |
| `roboverse_learn/il/policies/h_a2a/labels.py` | b_t, k*, b_{t-1} from a window; Eq. 1 decode; ρ/(1+ρ) decision; finger targets; numpy labels for every sampler window (reproduces SequenceSampler padding); `event_statistics` |
| `.../h_a2a/sampling.py` | `create_oversampled_dataloader`: drop-in for `create_dataloader`, switch windows weight ρ |
| `.../h_a2a/h_a2a_policy.py` | `HA2AImagePolicy`: arm-only A2A flow with b_{t-1} in the condition; event head (CE) or per-step BCE head; keeps the last gripper command between calls (`reset()` per episode; `obs["gripper_cmd_prev"]` overrides for open-loop evaluation) |
| `configs/policy_config/h_a2a.yaml` | H-A2A. Variants: `a2a_os` (A2A + oversampling), `a2a_bce`, `h_a2a_rho1`, `h_a2a_fullhist` (9-d source), `h_a2a_rho8`, `h_a2a_lambda05`, `h_a2a_lambda20` |
| `configs/train_config/laptop_6gb.yaml` | batch 8 × 4 accumulation |
| `runners/default_runner.py` | oversampled loader when `oversample_rho` is set; fp16 autocast + GradScaler; accumulation steps the optimizer every k micro-batches and EMA only on optimizer steps (released code stepped at micro-batch 0 and updated EMA every micro-batch); logs `optimizer_steps` |
| `runners/default_eval_runner.py` | `reset()` also resets the policy |
| `data2zarr_dp.py` | `--include_demos <file>` keeps only listed demos |
| `utils/lr_scheduler.py`, `utils/visualization.py` | compatibility fixes (diffusers, matplotlib ≥ 3.9) |
| `configs/dataset_config/robot_image_dataset.yaml` | dataset batch size follows the loader's |
| `scripts/h_a2a/` | `collect_bowl.sh`, `select_demos.py`, `build_bowl_zarr.sh`, `zarr_stats.py`, `smoke_test.sh`, `bench_step.py`, `train_tier1_bowl.sh` |
| `tests/` | `test_labels.py` (32), `test_h_a2a_policy.py` (21): labels, decode, threshold, padding, sampler, configs, loss/backward, inference, forced switch, runner hook |

## Remaining work (in order)

1. **Evaluation protocol** (blocks every result):
   - rollouts that do **not** stop at the first checker success; per-step log of gripper command, both measured
     finger positions, gripper–object distance, success flags;
   - **release-aware success** for Pick-Place Bowl: the first step where the released criterion holds, the gripper
     has closed at least once, and both measured fingers ≥ 0.015 (34 demos: 30 reach it, 4 end below 0.015, the
     re-grasp demo reaches it once);
   - metrics: success (released and release-aware), switch-time error and false-switch rate (open-loop on held-out
     episodes, using `gripper_cmd_prev`), toggles per episode, gripper–object distance at close, failure taxonomy
     (approach / grasp / transport / release), arm jerk and SPARC, latency;
   - statistics: exact permutation test over the 10 Bowl models (primary: H-A2A vs A2A, release-aware success),
     Wilson intervals, bootstrap;
   - speed: one 300-step episode currently takes ~50 s; profile (rendering, video writing) before running 100 states
     × 10 models.
2. **Held-out test states:** 100 new Pick-Place Bowl initial states sampled from the task file's ranges
   (bowl/plate ±2.4 cm, initial joints σ ≈ 0.02 rad), one file shared by all methods and seeds; Stack Cube uses
   trajectories 900–999 (97 replay).
3. **Tier 1 evaluation:** A2A and H-A2A × 5 seeds on the 100 held-out Bowl states; A2A-Th (A2A's fingers
   thresholded at 0.02) on every A2A checkpoint, no training; A2A also on the first 50 (seen) states for RQ1.
   First diagnostic: held-out loss split into arm / event parts, event accuracy per checkpoint (see Results).
4. **Stack Cube** (train trajectories 0–99, test 900–999) and **Open Drawer** (45 demos) data, with the same
   collection → selection → zarr → `zarr_stats.py` steps (Stack: proposal expects 97% no-switch windows);
   Tier 1 Stack Cube: A2A and H-A2A, seed 0.
5. **Tier 2**, in the proposal's order as compute allows: Stack seeds 1–2; Bowl `a2a_os`, `a2a_bce`, A2A-Noise,
   A2A-Mask and RQ3 ablations (`h_a2a_rho1`, `h_a2a_fullhist`) at 2 seeds; evaluation-only RQ4 (initial-pose
   perturbation ±0.04/0.08/0.16 rad, forced release), one-step sampling, event-triggered replanning; sensitivity
   (`h_a2a_rho8`, `h_a2a_lambda05`, `h_a2a_lambda20`); Open Drawer and RQ4(b). Not yet written: A2A-Noise and
   A2A-Mask configs, A2A-Th wrapper, RQ4 perturbation code.
6. **Analysis and report:** results table with per-seed numbers, failure taxonomy figure, switch-timing histograms,
   latency table, an answer to each success criterion (a)/(b)/(c) of the proposal; report notes from the paper check
   are in `CLAUDE.md`.
7. Update the proposal's compute paragraph: local RTX 4050 (6 GB), ~1.07 s per optimizer step with 8 × 4
   accumulation, ~72 min per Bowl run (was: Colab T4 estimates).
