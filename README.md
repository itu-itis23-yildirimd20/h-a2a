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

## Status (2026-12-23)

| Stage | State | Numbers |
| --- | --- | --- |
| Method code (labels, oversampling, H-A2A policy, variants) | done | `tests/` (68 tests with the evaluation tests) |
| Environment on WSL2 + RTX 4050 6 GB | done | MuJoCo 3.5.0, dm-control 1.0.37, fp16 |
| Pick-Place Bowl data | done | 50 demos → 39 replay → 34 release; 87.8% of windows have no switch (proposal: 88%) |
| Smoke test (train → checkpoint → sim rollouts) | passed | A2A and H-A2A, ~15 ms per policy call |
| **Tier 1 training, Pick-Place Bowl** | **done** | A2A and H-A2A × seeds 0–4, 30 epochs, 4,110 optimizer steps each, ~72 min/run |
| Evaluation code (held-out states, offline diagnostic, release-aware rollouts, A2A-Th, results table + permutation test) | done | `eval_check.sh` passed; 3 parallel runs = 2.7× faster |
| **Tier 2 Pick-Place Bowl: h_a2a_rho1, h_a2a_fullhist, a2a_bce, a2a_os (seeds 0, 1) + evaluation** | **done** | results below, `docs/h_a2a/eval_tier2_bowl/` |
| **Tier 1 evaluation, Pick-Place Bowl** | **done** | 20 runs, 1,750 episodes, ~3.5 h with `JOBS=3`; results below and in `docs/h_a2a/eval_tier1_bowl/` |
| Stack Cube, Open Drawer data | not started | |
| Tier 2 | not started | |

### Tier 1 Pick-Place Bowl results (2026-12-19)

Release-aware success on the 100 held-out states, mean ± std over seeds 0–4 (full table: `docs/h_a2a/eval_tier1_bowl/results.md`):

| method | release-aware success | per seed | main failures (500 episodes) | gripper switches / episode |
| --- | --- | --- | --- | --- |
| A2A-Th (A2A, fingers thresholded at 0.02) | **0.976 ± 0.029** | 0.93, 0.98, 0.97, 1.00, 1.00 | transport 7, release 3, grasp 2 | 2.42 |
| A2A | 0.728 ± 0.225 (seen states: 0.824) | 0.48, 0.83, 0.49, 0.93, 0.91 | grasp_miss 73, transport 59 | 3.43 (154 re-grasp episodes) |
| H-A2A | 0.244 ± 0.129 | 0.26, 0.13, 0.14, 0.45, 0.24 | release 153, no_close 136, grasp_miss 70 | 1.25 |

- **Primary test (criterion a): not met.** H-A2A − A2A = −0.484, exact permutation test two-sided p = 0.008: H-A2A is worse.
- **RQ1 holds:** A2A's failures are gripper failures (chattering, re-grasps); thresholding its finger output alone raises
  success from 0.73 to 0.98.
- **Why H-A2A fails:** its event head rarely switches. Offline on the held-out training episode it catches 21% of switch
  windows (A2A: 97.5%); in rollouts 136/500 episodes never close and 193/500 close but never open. The decision rule
  (switch if 1 − p0 > ρ/(1+ρ) = 0.8, fixed in the proposal) is too strict for a head that is rarely that sure.
- Latency per policy call (measured under 3 parallel runs): A2A 63.7 ms, H-A2A 70.0 ms (+10%, criterion c borderline;
  re-measure alone).
- The grip–bowl distance at close (~9.5 cm) uses finger-body origins; recompute with the demonstrations' definition
  before applying the proposal's 6.1 cm "premature" bound.

### Why H-A2A fails: checks (2026-12-19)

| check | result |
| --- | --- |
| labels vs an independent recomputation from the zarr (4,391 windows) | 0 mismatches: no label bug |
| event head on its training windows | p(switch) 1.00 on every switch window, k exact: fits its data perfectly |
| event head on the held-out training episode | p(switch) 0.27 on switch windows (close 0.5–0.8, release ~0.0) |
| switch threshold 0.8 → 0.5 (offline) | recall 0.21 → 0.26: the threshold is not the main cause |
| measured finger history frozen (copycat test) | no change: the head does not use the finger positions |
| training images vs rollout images | same camera, lights and colour means |
| H-A2A on the 50 seen states (closed loop) | 0.244, same as held-out: rollouts leave the demonstrated trajectories even from seen starts |
| latency alone on the GPU (`bench_latency.py`) | A2A 13.1 ms, H-A2A 18.9 ms per call (+43%): criterion (c) not met as implemented |

Reading: the event head memorises the 34 demonstrated trajectories and does not generalise to new ones, worst for
the release. Full numbers: `docs/h_a2a/eval_tier1_bowl/diagnose_event_head*.json`, `latency.json`.

### Tier 2 Pick-Place Bowl results (2026-12-20)

Release-aware success on the same 100 held-out states, seeds 0 and 1 (descriptive; compare with Tier 1 seeds 0 and 1).
Full table: `docs/h_a2a/eval_tier2_bowl/results.md`.

| method | seed 0 | seed 1 | mean | what it isolates |
| --- | --- | --- | --- | --- |
| A2A (Tier 1) | 0.48 | 0.83 | 0.655 | |
| A2A+OS | 0.40 | 0.89 | 0.645 | oversampling on A2A: no effect |
| A2A-Th (Tier 1) | 0.93 | 0.98 | 0.955 | binary output |
| A2A+OS thresholded | 0.98 | 0.99 | 0.985 | |
| H-A2A (Tier 1) | 0.26 | 0.13 | 0.195 | |
| H-A2A, ρ=1 (no oversampling, threshold 0.5) | 0.52 | 0.56 | 0.540 | oversampling hurts the event head (×2.8 without it) |
| H-A2A, 9-d history | 0.50 | 0.17 | 0.335 | gripper back in the source: small, unstable gain; 91 release failures |
| A2A-BCE (per-step head, oversampling) | 0.68 | 0.88 | 0.780 | event-time vs per-step: per-step is far better |

RQ3 reading (two seeds, not tested): thresholding is the dominant factor; the event-time head is the weak part of
H-A2A, made worse by oversampling; oversampling does nothing for A2A.

### Sensitivity (2026-12-21, seed 0, 100 test states; descriptive)

H-A2A seed 0 at λ=1, ρ=4: 0.26. λ=0.5: **0.54**, λ=2: 0.12, ρ=1: 0.52, ρ=8: 0.11. Stronger gripper loss or more
oversampling makes the event head worse; weaker makes it better.

### H-A2A v2 selection (2026-12-21, post hoc, on 50 VALIDATION states, seed 20261221; test states untouched)

All candidates without oversampling (ρ=1), seed 0. Rule fixed before the results: highest release-aware success,
the simpler candidate if within 0.04 (order ρ=1 < v2a < v2b < v2c).

| candidate | change | validation success | failures (50) |
| --- | --- | --- | --- |
| H-A2A (Tier 1) | | 0.28 | release 18, no_close 10 |
| ρ=1 | no oversampling | 0.56 | release 11 |
| v2a | + stop-gradient into the encoders | **0.00** | release 43 (bowl on the plate in 86%, never released) |
| **v2b** | + head dropout 0.3 + label smoothing σ=1 | **0.70** | no_close 7, grasp_miss 7, release 0 |
| v2c | all three | **0.00** | release 46 |
| A2A / A2A-Th (reference) | | 0.52 / 1.00 | |

**Winner: `h_a2a_v2b`.** Reading: the head must shape the image features to learn the release (with stop-gradient it
never releases), but unregularised it memorises the demonstrations; dropout and soft timing targets keep the shaping
and stop the memorising. Next: `WINNER=h_a2a_v2b bash scripts/h_a2a/v2_final.sh` (seeds 0-4, then the 100 test states
once). Full tables: `docs/h_a2a/v2_select/`.

### H-A2A v2b on the test states (2026-12-23, post hoc, descriptive)

`h_a2a_v2b` (no oversampling, head dropout 0.3, label smoothing σ=1), seeds 0-4, the same 100 test states, evaluated once.
Full table: `docs/h_a2a/v2_final/results.md`.

| method | per seed | mean ± std | vs v2b: exact permutation p (two-sided) |
| --- | --- | --- | --- |
| **H-A2A v2b** | 0.67, 0.72, 0.68, 0.61, 0.78 | **0.692 ± 0.063** | |
| H-A2A (Tier 1) | 0.26, 0.13, 0.14, 0.45, 0.24 | 0.244 ± 0.129 | 0.008 (v2b better, +0.45) |
| A2A | 0.48, 0.83, 0.49, 0.93, 0.91 | 0.728 ± 0.225 | 0.73 (no difference) |
| A2A-Th | 0.93, 0.98, 0.97, 1.00, 1.00 | 0.976 ± 0.029 | 0.008 (A2A-Th better, +0.28) |

- Validation predicted the test well (seed 0: 0.70 on validation, 0.67 on test).
- v2b fixes the memorisation: from 0.24 to 0.69, as good as A2A and with a third of its seed-to-seed spread; 2.50
  gripper switches per episode (A2A 3.43). It does not reach thresholded A2A.
- Failures (500 episodes): grasp_miss 72, release 35, transport 27, no_close 20.

### Training results (2026-12-13)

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

## Evaluate (Tier 1, Pick-Place Bowl)

```bash
source ~/venvs/h-a2a/bin/activate && cd /mnt/c/Users/defne/Desktop/robotikproje
mkdir -p logs && bash scripts/h_a2a/eval_check.sh 2>&1 | tee logs/eval_check.log          # ~15 min: checks + timing
mkdir -p logs && JOBS=3 bash scripts/h_a2a/eval_tier1_bowl.sh 2>&1 | tee logs/eval_tier1_bowl.log   # overnight
```

- `make_heldout_states.py` writes the 100 held-out initial states (seed 20261213) as
  `roboverse_data/trajs/libero90/..._traj_heldout100_v2.pkl` (the name must end in `_v2.pkl` for `get_traj`).
  Same ranges as the task file: bowl and plate xy ±2.5 cm, arm joints N(file mean, file std) clipped to the file range;
  median distance to the closest demonstration 1.3 cm.
- `diagnose_heldout.py`: no simulator. Per checkpoint on the held-out training episode: loss split into arm and
  gripper parts, arm MAE, gripper step accuracy, event accuracy, switch recall, false-switch rate, switch-time error.
  A2A's binary command is its finger output thresholded at 0.02, so all methods are scored the same way.
- `evaluate.py`: one checkpoint × one state set. Release-aware success (checker + closed at least once + both measured
  fingers ≥ 0.015); does not stop at the first checker success, stops after release-aware success held 10 steps or at
  300 steps. Logs every step to `episodes/NNNN.npz`, metrics to `episodes.jsonl` (resumable), `summary.json`.
  Failure types: `no_close`, `grasp_miss` (closed, bowl never lifted 2 cm), `transport` (lifted, never on the plate),
  `release` (on the plate, gripper never ended open). `--gripper_threshold` = A2A-Th. Camera renders rgb only
  (the released evaluate also rendered depth, unused by the policy); `--video_every N` for videos.
  The checkpoints were trained with `eval_enable=False`, so their stored eval config says end-effector control;
  `evaluate.py` sets joint-position control as in `smoke_test.sh`.
- `eval_tier1_bowl.sh`: 20 runs (A2A, H-A2A × 5 seeds held-out; A2A-Th × 5 held-out; A2A × 5 on the 50 seen
  states), `JOBS` in parallel, re-run to continue. Ends with `aggregate_eval.py` → `eval_outputs/tier1/bowl/results.md`:
  per method mean ± std over seeds, failure counts, gripper switches, and the exact permutation test (252 splits;
  the smallest possible one-sided p is 1/252 = 0.004).

## Stack Cube: how to do it (Tier 1, not started)

Written so that anyone (or their Claude) can run it from this README. Read "Conventions that must not change" first.

**Wait for one thing before training:** the H-A2A diagnosis of 2026-12-19 (`diagnose_bowl_today.sh`, Remaining work 2).
If it finds a bug in the event head or its labels, it must be fixed before any Stack training. Data collection can start now.

**Task.** `maniskill.stack_cube` (`roboverse_pack/tasks/maniskill/stack_cube.py`): put the red `cube` on the blue `base`;
the checker is the cube inside a ±2 cm box relative to the base. 1,000 generated demonstrations,
`roboverse_data/trajs/maniskill/stack_cube/v2/franka_v2.pkl.gz` (downloaded from Hugging Face on first use).
The gripper closes once and is binary (no ramp, no release in the demonstrations); the proposal expects about 97% of
windows without a switch.

**Data (proposal: train on trajectories 0–99, test on 900–999).**
1. Copy `scripts/h_a2a/collect_bowl.sh` to `collect_stack.sh`: task `maniskill.stack_cube`, `--cust_name=h_a2a`,
   MuJoCo as for the bowl. `collect_demo.py` replays every trajectory of its split (`--split train` = first 90%,
   0–899), so stop early: `--num_demo_success 100` (the pilot replayed all of 0–99), then check that the saved demos
   are exactly 0–99.
2. Keep demos whose commanded finger closes (`select_demos.py` checks close then release for the bowl: for Stack,
   require the close only), build the zarr with `data2zarr_dp.py --include_demos`, then `zarr_stats.py`
   (expect ~97% no-switch windows).
3. Test states: trajectories 900–999 of the same file (the pilot replays 97 of them). Check that `get_traj` reads
   the `.pkl.gz` file and that `evaluate.py --episodes 900:1000` (or `--split test` in collection) selects them.

**Training.** Copy `train_tier1_bowl.sh` to `train_tier1_stack.sh`: same `policy_config` (`a2a`, `h_a2a`),
`train_config=laptop_6gb`, 30 epochs, at most 250 optimizer steps per epoch (= 7,500 steps), `eval_enable=False`,
output `il_outputs/tier1/stack/<policy>/seed<k>/`. Tier 1 = seed 0 for A2A and H-A2A (~2.2 h each on an RTX 4050);
criterion (b) also needs seeds 1 and 2. **All Stack runs of a seed on the same GPU type** (proposal rule); run a
40-micro-batch preflight first, as the bowl script does.

**Evaluation.** `evaluate.py` is Bowl-specific (task name, `akita_black_bowl`/`plate`, release-aware success, lift
height, failure types). Make a Stack version next to it (objects `cube`/`base`, success = the task checker, failure
types approach / grasp / transport) without changing what the Bowl results used. Same as Bowl: final epoch, no
checkpoint selection, A2A-Th on every A2A checkpoint, A2A also on the first 50 states of the file.
Criterion (b) metrics, open-loop on the 97 replayed trajectories 900–999: switch-time error (a predicted close
within the 12 steps before the demonstrated close counts as on time, otherwise the distance to it), false-switch
rate, share of intermediate finger targets (0.005–0.035) in switch chunks; closed-loop: gripper-related failures.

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
| `scripts/h_a2a/` | data and training: `collect_bowl.sh`, `select_demos.py`, `build_bowl_zarr.sh`, `zarr_stats.py`, `smoke_test.sh`, `bench_step.py`, `train_tier1_bowl.sh`; evaluation: `make_heldout_states.py`, `diagnose_heldout.py`, `evaluate.py`, `eval_check.sh`, `eval_tier1_bowl.sh`, `aggregate_eval.py`; after the bowl results: `diagnose_event_head.py`, `bench_latency.py`, `diagnose_bowl_today.sh`, `evaluate_variant.py` + `eval_bowl_exploratory.sh` (exploratory switch threshold) |
| `tests/` | `test_labels.py` (32), `test_h_a2a_policy.py` (21): labels, decode, threshold, padding, sampler, configs, loss/backward, inference, forced switch, runner hook; `test_evaluate.py` (15): release-aware success, failure types, A2A-Th, metrics, k from a chunk |

## Remaining work (in order)

1. **Bowl analysis** from the saved per-step logs (`eval_outputs/tier1/bowl/*/seed*/*/episodes/*.npz`, not in git):
   Wilson intervals and bootstrap, premature closes, arm jerk and SPARC up to the first close, switch-timing
   histograms; latency of A2A vs H-A2A measured alone.
2. **H-A2A diagnosis:** check the event labels against the policy's chunk alignment once more, the head's
   p(no switch) on switch windows, and a threshold sweep offline. Exploratory (labelled post hoc, not the primary
   test): H-A2A rollouts with threshold 0.5, no retraining.
3. Stack Cube next (Tier 1), then criterion (b) needs Stack seeds 2–3.
4. **Stack Cube** (train trajectories 0–99, test 900–999) and **Open Drawer** (45 demos) data, with the same
   collection → selection → zarr → `zarr_stats.py` steps (Stack: proposal expects 97% no-switch windows);
   Tier 1 Stack Cube: A2A and H-A2A, seed 0.
5. **Tier 2**, in the proposal's order as compute allows: Stack seeds 1–2; Bowl `a2a_os`, `a2a_bce`, A2A-Noise,
   A2A-Mask and RQ3 ablations (`h_a2a_rho1`, `h_a2a_fullhist`) at 2 seeds; evaluation-only RQ4 (initial-pose
   perturbation ±0.04/0.08/0.16 rad, forced release), one-step sampling, event-triggered replanning; sensitivity
   (`h_a2a_rho8`, `h_a2a_lambda05`, `h_a2a_lambda20`); Open Drawer and RQ4(b). A2A-Th is `evaluate.py
   --gripper_threshold`. Upstream already has an A2A-Noise policy (`policies/a2a/a2a_noise_policy.py`,
   `policy_config/a2a_noise.yaml`): check its noise against the proposal before using it. Not yet written: A2A-Mask,
   RQ4 perturbation code.
6. **Analysis and report:** results table with per-seed numbers, failure taxonomy figure, switch-timing histograms,
   latency table, an answer to each success criterion (a)/(b)/(c) of the proposal; report notes from the paper check
   are in `CLAUDE.md`.
7. Update the proposal's compute paragraph: local RTX 4050 (6 GB), ~1.07 s per optimizer step with 8 × 4
   accumulation, ~72 min per Bowl run (was: Colab T4 estimates).
