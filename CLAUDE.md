# H-A2A — notes for Claude Code

**Branch of the main training, not merged.** Merge into `dev` or `main` only after the whole team has agreed. `berker/gripper-commands-and-new-tasks`
is the version that the notebook of 2026-12-26 runs: push nothing there while a training uses it.

Start with `README.md` (status, results so far, setup, remaining work). This file adds what an assistant needs to
work safely in this repo. Code, comments and commit messages in English. The team writes to you in Turkish: answer in
casual Turkish, give complete runnable results, and fix everything you can see in one pass rather than one error at a
time. Do not split work by teammate unless asked.

## The project (YZV406E Robotics, ITU, fall 2026)

Proposal: `docs/h_a2a/proposal.pdf`. Base method: A2A (Jia et al., RSS 2026, arXiv 2602.07322); this repo is its
released code (RoboVerse fork). A2A flows from a latent of the last 8 measured joint positions to the latent of the
next 8 actions. The gripper is a switch, so this continuity prior copies "no switch" (copycat) or averages "switch now /
later" into half-closed fingers.

H-A2A = A2A's flow for the 7 arm joints only (condition [c, b_{t-1}]) + an event head predicting k ∈ {0..8}
(0 = no switch in the chunk, k = first switch at chunk step k). Gripper chunk from Eq. 1 (one flip at k).

## Fixed decisions (do not change without asking)

- **Layout:** RoboVerse joint_pos vectors are sorted by joint name: `[finger1, finger2, joint1..joint7]`.
  Fingers = indices 0–1, arm = 2–8 (`finger_dims: [0, 1]`). The proposal text writes the arm first; the data does not.
  `action_to_dict` in the eval runner maps actions with the same sorted order.
- b_t = 1 (closed) iff commanded finger target < 0.02 (open 0.04, closed 0; demos close to ≈0.005). Labels from
  UNNORMALIZED actions.
- λ_g = 1, ρ = 4 (switch windows sampled 4x); decision: switch iff 1 − p(0) > ρ/(1+ρ), at argmax_{k≥1} p(k).
- 30 epochs, 250 optimizer steps of batch 32 per epoch at most (Bowl: 137 per epoch → 4,110 steps); final epoch, no
  checkpoint selection; all 8 actions of a chunk executed; A2A's 6 integration steps; fp16 for all methods.
- On 6 GB GPUs: `train_config=laptop_6gb` (8 × 4 accumulation, `max_train_steps: 1000` micro-batches). Same gradient
  as batch 32 (losses are batch means, the encoder uses GroupNorm).
- Release-aware success (Pick-Place Bowl): first step where the released criterion holds, the gripper has closed at
  least once, and both measured fingers ≥ 0.015; rollouts do not stop at the first checker success.
- Primary test: H-A2A vs A2A, release-aware success, Bowl, seeds 0–4, exact permutation test over the 10 models.
- A2A-Noise ε=0.02 with independent pairing (no minibatch OT); A2A-Mask ε=0.02 on the arm only; A2A-BCE threshold 0.5.
- First stage: both methods of a seed on the same GPU type (now noted per training in `card.json`); latency on one machine.

## Environment (Defne's machine; teammates: see README "Setup")

- WSL2 Ubuntu 24.04, RTX 4050 Laptop 6 GB. Repo on Windows: `/mnt/c/Users/defne/Desktop/robotikproje`.
- venv `~/venvs/h-a2a` (Python 3.10, uv); pins in `requirements-h_a2a.txt` (MuJoCo 3.5.0 ↔ dm-control 1.0.37).
- ROS Jazzy is sourced in `~/.bashrc` and puts Python 3.12 packages on PYTHONPATH → `unset PYTHONPATH` (the venv's
  activate does it; all scripts do it). Run with `PYTHONPATH=$(pwd)` from the repo root.
- `MUJOCO_GL=egl`; the EGLError at interpreter exit and `No module named 'OpenGL_accelerate'` are harmless.
- `tee logs/x.log` needs `logs/` to exist first: `mkdir -p logs && ...`.
- Speed: ~1.07 s per optimizer step (8 × 4), ~72 min per Bowl run; one 300-step evaluation episode ~50 s (not yet
  profiled). Batch 32 at once needs ~11.5 GB and spills to shared memory (5–6× slower).
- Tests: `python -m pytest tests -q` → 212 passed. pyproject's testpaths point to metasim/test; always pass `tests`.
- Git: `.gitattributes` forces LF; 94 upstream files under `roboverse_pack/tasks/` are CRLF in the index, leave them.
  Defne runs git from Git Bash on Windows; from WSL run `git config core.filemode false` first. Push credentials live
  on the Windows side. Data, checkpoints and logs are git-ignored (`roboverse_demo/`, `data_policy/`, `il_outputs/`,
  `logs/`, `*.ckpt`).
- Never edit training code (policy, runner, configs) while a training queue runs: queued runs import the code on disk
  when they start. Add new files instead.

## State on 2026-12-27 (read before anything below)

- The LIBERO files store measured finger positions as finger targets, so the open / close command is lost (README, "Read this
  first"). First-stage Bowl results were trained on these targets. Do not explain the Bowl gap by the continuity prior
  until the Bowl runs with `--gripper motion` are done.
- New work uses `task_sim.py`, `collect_task.py`, `evaluate_task.py`, `run_task.py` and the Colab notebook for `bowl`,
  `stack_cube`, `stove_pan`. The first-stage scripts stay as they are, so their results remain reproducible.
- Stove + Pan runs as `stove_pan_firm`: with RoboVerse's finger contacts the pan turned in the hand (README, "Second finding"). Never mix
  its results with older ones of `stove_pan`. Bowl and Stack Cube keep RoboVerse's contacts.
- H-A2A is now v5 (`h_a2a_v5_policy.py`): A2A untouched plus a detached gripper network. A2A and A2A-Th are evaluated from the v5
  checkpoints (`_flow`, `_flow_th`), so do not train `a2a` separately for the comparison.
- The v5 network learns the commands that the finger motion shows (`gripper_labels: motion`). Until 2026-12-26 it learned the 0.02 m rule, as
  A2A-Th. Where the commands are right both give the same labels; trainings on data without commands must not be mixed. `recipe.py` checks
  this: `run_task.py` never uses a finished training whose settings, data or labels are not those of the planned one.
- **H-A2A on data without commands is `h_a2a_v5_commands`** (`dataset_config.finger_targets=commands`): the commands read from the finger motion
  teach the whole policy, because an arm that learns finger positions steers worse (README, "Without the commands the arm suffers too").
  `h_a2a_v5` on the same data holds A2A and A2A-Th, which know nothing of commands. On data with commands H-A2A is `h_a2a_v5_full`.
- The motion rule exists in two forms: both fingers must move (`BOTH` and `dated_back`, only for `h_a2a_v5_commands`), or their mean (labels of `h_a2a_v5`, A2A-M,
  the replays with `--gripper motion`). Finished trainings and data depend on the second form, so do not change it.
- Main training: results only in `<folder>/main_training`, one person per task and Drive. Earlier trainings come in through `--reuse`, never by hand.
- `--lost` takes the gripper commands away (finger positions as in the LIBERO files; images, joints and arm targets stay the same). Bowl's
  version without commands is RoboVerse's own file (`--gripper recorded`). `stack_cube_near`: Stack Cube with a start area of 5 x 5 cm per cube.
- The arm is not our question: it is A2A's in every method. `hand_or_arm.py` measures the hand by itself (`--alone`), next to the success.
- The quick study without images (`state_study.py`) decides what is worth training on Colab. Compare several seeds: one run varies by ± 0.04.
- Choose on `--split dev`, report `--split test` once.
- Work on a branch; `main` changes only after the team agrees.

## First-stage log (from 2026-12-13)

- Pick-Place Bowl zarr: `data_policy/libero_90.kitchen_scene1_put_the_black_bowl_on_the_plateFrankaL0_obs:joint_pos_act:joint_pos_34.zarr`
  (34 releasing demos of 39 replays; `logs/bowl_release_demos.txt`; demo 3 is the re-grasp).
- Tier 1 Bowl training done: `il_outputs/tier1/bowl/{a2a,h_a2a}/seed{0..4}/checkpoints/30.ckpt`, logs in
  `logs/tier1_bowl_*.log`, summary `logs/tier1_bowl_summary.txt`. Per-epoch losses in each run's `logs.json.txt`.
- H-A2A's held-out-episode loss is lowest at epoch 5 and rises after (train loss keeps falling); A2A's falls
  steadily. The val set is one episode; check event accuracy / switch-time error per checkpoint before concluding.
- Evaluation code written (evening 2026-12-13), tested only without the simulator (sandbox has no scene assets):
  `make_heldout_states.py`, `diagnose_heldout.py`, `evaluate.py`, `eval_check.sh`, `eval_tier1_bowl.sh`,
  `aggregate_eval.py`, `tests/test_evaluate.py`. Checkpoint cfgs carry the default end-effector eval config
  (trained with eval_enable=False); `evaluate.py` forces joint_pos control. A2A-Th decides both fingers from
  finger 1 (the finger that defines b_t). Measured fingers are compared with abs() >= 0.015.
- 2026-12-19: Tier 1 Bowl evaluation done (README "Tier 1 Pick-Place Bowl results"). A2A-Th 0.976, A2A 0.728,
  H-A2A 0.244; primary test not met (H-A2A worse, two-sided p = 0.008). H-A2A's event head rarely passes the 0.8
  switch threshold. Results copied to docs/h_a2a/eval_tier1_bowl/ (eval_outputs/ is git-ignored).
- 2026-12-19/20: H-A2A diagnosis (no bug; event head memorises the demo trajectories; copycat and threshold ruled
  out; latency +43%) and Tier 2 Bowl (rho1 0.54, fullhist 0.335, a2a_bce 0.78, a2a_os 0.645, a2a_os_th 0.985;
  seeds 0-1). Scripts: train_tier2_bowl.sh, eval_tier2_bowl.sh (POLICIES/SEEDS env select runs).

## Notes from checking the papers (for the report)

- ∆-flow (2610.15794) masks gripper noise without an ablation, uses σ=0.5 in normalized action space (our 0.02 is
  A2A's / FLASH's scale), and uses COMMANDED action history as source (ours: measured joints, as A2A's code).
- Keyframe-Focused IL weights changepoint losses (found via a copycat MLP); we resample known switch windows.
  Oversampling also reweights the arm losses → report arm jerk/SPARC for ρ=1 vs ρ=4.
- 3D Diffuser Actor's openness head reads the denoised trajectory tokens; our A2A-BCE reads (c, z0, b).
- A2A Fig. S8: A2A itself is effectively deterministic (single mode), supporting WarmPrior's critique.
- VITA: without the decoder-through-ODE loss the latent space collapses (0% success); keep A2A's consistency and
  flow-reconstruction terms on the arm.
- TOPS (2610.36694) not yet checked: the 76.9% gripper-loading claim rests on it.
- 2026-12-21: sensitivity (seed 0: lambda05 0.54, lambda20 0.12, rho8 0.11) and v2 selection on 50 validation
  states: v2b (rho1 + head dropout 0.3 + label smoothing 1) 0.70 wins; v2a/v2c (stop-grad) 0.00, never release.
  Next: WINNER=h_a2a_v2b bash scripts/h_a2a/v2_final.sh; then push v2 files + docs/h_a2a/v2_select.
- 2026-12-23: v2b final, 100 test states, seeds 0-4: 0.692 +- 0.063 (H-A2A 0.244, p 0.008; A2A 0.728, p 0.73;
  A2A-Th 0.976, p 0.008). First-stage Bowl experiments done.
