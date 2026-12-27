# H-A2A: Event-Timed Gripper Prediction for Action-to-Action Flow Matching

> **Branch of the main training (2026-12-27), not merged.** New against `berker/gripper-commands-and-new-tasks`: where a file has no gripper
> commands, H-A2A reads them from the finger motion and teaches them to the whole policy (`h_a2a_v5_commands`), every task also runs without
> gripper commands (`--lost`), and Stack Cube has a smaller start area (`stack_cube_near`).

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

## Read this first: the gripper commands in the LIBERO data (2026-12-26)

In RoboVerse's LIBERO files the finger "target" of step t is the finger **position measured at step t + 1** (0.0 mm apart).
The operator's open / close command is lost. Executing or imitating these targets presses more weakly on the object (median
0.56 N instead of 0.81 N on Pick-Place Bowl) and grasps slip more often.

| demonstrations replayed open-loop, goal reached | as recorded | closed iff < 0.02 | recovered from finger motion |
| --- | --- | --- | --- |
| Pick-Place Bowl | 41/50 | 50/50 | 50/50 |
| Stove + Pan (turn on the stove, put the pan on it) | 4/50 | 35/50 | 36/50 |
| Stack Cube (files already store commands) | 100/100 | – | – |
| Stack Cube with its commands removed in the same way | 0/100 | 38/100 | 100/100 (`--settle 6`) |

All Bowl results below were trained on the recorded targets. 132 of A2A's 136 failures there are `grasp_miss` or `transport`;
for A2A-Th, which always executes a full close, it is 9 of 12. So part of what we read as a weakness of A2A's continuity
prior may be a property of the data. **A first image-based A2A trained on recovered commands (47 demonstrations,
one seed, 100 dev states) reaches 100/100**, against 0.728 below (34 demonstrations, five seeds, other states). The comparison that
isolates the commands (`--common`, same 36 demonstrations, five seeds, test states) is still to be run; until then, do not describe
the Bowl gap as a property of the method.

The last row is a check with a known answer: Stack Cube stores the true commands. `--remove_command` replaces them by the finger
positions measured one step later, as in the LIBERO files, and the three ways start from there. The cube is as wide as the threshold (the
fingers hold it at 17.5 to 22.5 mm each), so the 0.02 rule fails. The motion rule returns the true command at every step of 788
demonstrations (those of the first 800 that reach the goal). Two limits: these demonstrations close once and never release, and the rule needs `settle=6` here, because the fingers
run 5 mm into the soft contact and spring back, which it otherwise reads as a release. The LIBERO data are built with `settle=0`; with
6, the replays reach 50/50 on Bowl and 34/50 on Stove + Pan.

**A finger that is pushed is no command (2026-12-27).** Where the hand comes down close to an object, the object can push one finger aside. The
opening shrinks as in a grasp, and the rule reads a close that nobody commanded, often followed by a release while the object is held. A
command moves both fingers, so the commands that H-A2A learns now also need 2 mm of movement from each of them (`BOTH`). Where the object
blocks one finger, as the handle of the pan does, that finger moves up to ten steps after the command, so the close is then dated back to where
the movement began. Counted against the true commands, on finger positions one step later as RoboVerse stores them:

| demonstrations with the right switches (steps with a wrong command) | mean of both fingers | and both of them move |
| --- | --- | --- |
| `stack_cube_near`, commands removed, 92 demonstrations | 82 (3.4%) | 92 (0.0%) |
| Stack Cube in RoboVerse's area, commands removed, 788 | 788 (0.0%) | 788 (0.0%) |
| LIBERO originals: Bowl, Stove + Pan, butter, ketchup, pudding, 250 | 237 (3.8%) | 244 (3.5%) |

The setting was chosen on these demonstrations, not on the success of a policy. The replayed data sets were built before, with the first form
of the rule (`--gripper motion`), and stay as they are: there the robot executed those commands, so they are the right ones.

Training on the same data shows what the loss alone does to a policy (object poses instead of images, 300 demonstrations, 22,500 steps,
100 dev starts, two trainings). The motion rule returns the stored commands exactly, so it also restores the first row. The cube is as
wide as the threshold, so A2A-Th does not make up for the lost command. Reading the command from the finger motion does, in the labels of
H-A2A v5 (below) or directly on A2A's output (A2A-M):

| Stack Cube | A2A | A2A-Th | A2A-M | H-A2A v5 |
| --- | --- | --- | --- | --- |
| commands as stored | 0.80, 0.86 | 0.81, 0.86 | 0.84, 0.87 | 0.80, 0.86 |
| commands removed as in the LIBERO files (`state_study.py --lost`) | 0.00, 0.00 | 0.23, 0.28 | 0.70, 0.73 | 0.68, 0.72 |

LIBERO's original files (Hugging Face `yifengzhu-hf/LIBERO-datasets`, `libero_90`, `actions[:, 6]`) still hold the true commands. In all 250
recordings of 5 tasks RoboVerse's finger target equals the finger position measured there, so the command was lost in the conversion.
Compared with the true commands, the 0.02 rule is wrong at 9.1% of the steps on Bowl and 12.0% on Stove + Pan, the motion rule at 3.2%
and 5.7%. Both rules close late, by 6 steps and by 2 in the median.

- `roboverse_learn/il/policies/h_a2a/gripper_commands.py` recovers the commands (`--gripper motion`, the default of the new scripts).
- `python scripts/h_a2a/replay_gripper.py --task bowl` reproduces the table row by row; the last row is
  `--task stack_cube --demos 0 100 --remove_command --settle 6`.

## Second finding: the pan turned in the hand (2026-12-26)

On Stove + Pan the simulated pan hung down from the fingers, stayed too low and knocked over the moka pot next to the stove. In
LIBERO's own recordings of the same motions it stays level. MuJoCo contacts of dimension 3 (`condim`), which RoboVerse's fingers have, only
resist sliding; the pan's friction against twisting (0.3 in its LIBERO file) needs dimension 4, which LIBERO's finger meshes have.
`contact_study.py` replays all 50 demonstrations with recovered commands and compares the pan with its recorded path (medians):

| Stove + Pan | goal reached | distance to the recorded path | tilt in the hand | highest point | moka pot knocked over |
| --- | --- | --- | --- | --- | --- |
| LIBERO's recording | | | 9° | 22 cm | 2/50 |
| RoboVerse's fingers (condim 3) | 36/50 | 7.6 cm | 25° | 14 cm | 28/50 |
| condim 4 on the finger meshes only | 41/50 | 5.4 cm | 14° | 17 cm | 19/50 |
| condim 4 on the whole finger (`stove_pan_firm`) | 45/50 | 2.6 cm | 8° | 21 cm | 1/50 |

`stove_pan_firm` is Stove + Pan with this one change; `--plan stove_pan` uses it for data and evaluation, 42 instead of 34 demonstrations are
usable. The setting was chosen by the distance to the recorded path, not by the success of a policy. LIBERO's gripper file sets dimension 4
on the finger meshes only, but it has one pad per finger where RoboVerse has five small ones, so it cannot be copied line by line; the
whole finger comes closest to the recordings. LIBERO's other gripper settings are left out, because they move the median path by at most
0.4 cm once the contact has dimension 4: stiffer fingers (`kp` 1000) 46/50 and 2.2 cm, `impratio` 20 with the elliptic friction cone 39/50
and 2.7 cm, all three 39/50 and 2.5 cm.
Bowl and Stack Cube stay as RoboVerse has them: with recovered commands the bowl follows its path to 1.9 cm in 50/50 replays (condim 4: 2.0 cm,
49/50), and the cube is placed in 100/100 replays either way.

## Second stage: three tasks with recovered commands

Tasks: `bowl`, `stack_cube`, `stove_pan_firm` (Stove + Pan, two grasps and two releases). Stove + Pan takes the place of Open Drawer, where the
gripper does not decide the outcome: the drawer opens in 46 of 50 replays as recorded, 46 with the gripper always open, 46
with the 0.02 threshold (which closes in only 9 demonstrations) and 30 with a full close recovered from the finger motion.
Its partial closes are also the limit of the recovery: do not use `--gripper motion` where a demonstration closes partly on purpose.
Everything runs from one Colab notebook, `notebooks/h_a2a_colab.ipynb`, or directly:

```bash
uv pip install -r requirements-colab.txt     # after torch 2.7.1 / torchvision 0.22.1
python scripts/h_a2a/run_task.py --plan stove_pan --store <folder>/main_training --reuse <folder> --preflight   # data, short test, time estimate
python scripts/h_a2a/run_task.py --plan stove_pan --store <folder>/main_training --reuse <folder>               # also: bowl, stack_cube
```

The plans (`PLANS` in `run_task.py`) train H-A2A v5 (below) five times on each version of the data. A2A, A2A-Th and A2A-M are evaluated
from its checkpoints, which contain them: the same arm, with A2A's finger targets as they are, closed iff < 0.02 m, or read by the motion
rule. Where the commands are lost there are five more trainings, `h_a2a_v5_commands`: the commands read from the finger motion take the place
of the finger positions, for the arm network and for the gripper network. **They are H-A2A on data without commands.** `h_a2a_v5` on the same
file learns it as it is; its `_full` is the version of 2026-12-26, in which only the gripper network learned the commands. On data with
commands both are the same training, so it exists once, as `h_a2a_v5`. `analyze_tasks.py` puts the right one into the tables. The first
H-A2A (v2b) needs trainings of its own. It takes part with the ones it has from earlier runs (Bowl, Stove + Pan).

| plan | results folder | gripper commands | demonstrations |
| --- | --- | --- | --- |
| `bowl` | `bowl_motion_common` | recovered from the finger motion | 36 |
| | `bowl_recorded_common` | lost: RoboVerse's file as it is | the same 36 |
| `stove_pan` | `stove_pan_firm` | recovered from the finger motion | 42 |
| | `stove_pan_firm_lost` | lost, as in RoboVerse's file | the same 42 |
| `stack_cube` | `stack_cube_near` | as stored | 92 |
| | `stack_cube_near_lost` | removed as in the LIBERO files | the same 92 |

On Bowl the robot also executes the finger positions of the file when the demonstrations are replayed (`--gripper recorded`), and `--common`
keeps the 36 of 50 demonstrations that both versions replay successfully. `--lost` changes only the two finger targets: the robot executes
the commands, so images, joints and arm targets stay identical.

**No result of another experiment can end up in these numbers unnoticed.** The main training has a folder of its own. A finished training is
used only if it is the one that would be made now: `recipe.py` compares all settings, the data and the open / closed labels with what the
checkpoint itself records. In the folder of the main training anything else stops the run. With `--reuse`, trainings of an earlier folder are
copied together with their rollouts if they pass, and made again if not. `card.json` next to every checkpoint names the code version, the
data, the settings and the GPU, and `analyze_tasks.py` says so if trainings of one row differ in more than their seed. Tested on 2026-12-27:
with right commands, the code of the first camera runs (`c72db02`), of the approved plan (`ee7e039`) and of this branch give the same
35,093,775 numbers after six training steps, and a rollout is identical at every step. Without commands A2A's part is still the same and only
the gripper network differs, because its labels changed.

`--moved 4` (`demo_augment.py`) adds four episodes per demonstration at new object
positions, drawn from the same area as the evaluation starts. No evaluation start is among them: on Stove + Pan the nearest training start is
at least 0.26 cm away (pan and moka pot together), 0.8 cm in the median and 1.3 cm without the new positions.

Stack Cube starts in a smaller area than in RoboVerse. There its cubes lie anywhere in 38 x 58 cm and turned at random. With camera images, 300
demonstrations and 90 epochs every method solves only 9 to 16 of 100 new starts, but 10 of 15 starts seen in training: the hand comes down
about 1.5 cm beside the cube, so the gripper cannot be compared. In `stack_cube_near` each cube starts in a box of 5 x 5 cm and unturned, as the
objects of the LIBERO tasks do. Its training data are the first 100 demonstrations, moved into the boxes and turned back (`demo_augment.py`);
92 of them still stack the cube. The test starts are new positions in the same boxes. The large area remains as the plan `stack_cube_wide`. Why
it has 90 epochs: state-based study, A2A, success on new starts, one seed each:

| Stack Cube | 7,500 steps (30 epochs) | 22,500 steps (90 epochs) |
| --- | --- | --- |
| 99 demonstrations | 0.17 | 0.16 |
| 300 demonstrations | 0.40 | 0.87 |

Stove + Pan gains nothing from the longer training with A2A (0.88 and 0.87) and stays at 30 epochs like Bowl; H-A2A v2b goes from 0.60
to 0.70 there, so check it at 90 epochs before calling a gap final.

A run collects the data, trains (30 or 90 epochs × 250 steps of batch 32), evaluates each policy of a checkpoint once on 100 test states
and copies every finished piece to `<folder>`; running it again continues. The GPU type may change between sessions: A2A, A2A-Th and v5
share a training, and `card.json` next to every checkpoint says where it was trained.
The motionless end of a demonstration is cut before training: every Stack Cube file is padded to 248 steps, a median of 117 of
them after the cube is in place, so almost half of the untrimmed windows show a robot that stands still.
Choices are made on the `dev` states only (`--split dev`), final numbers come from the `test` states.

| file | what |
| --- | --- |
| `scripts/h_a2a/task_sim.py` | the tasks: demonstrations, dev / test states, simulator, finger contacts |
| `scripts/h_a2a/collect_task.py`, `evaluate_task.py`, `run_task.py` | data, closed-loop evaluation, resumable queue |
| `scripts/h_a2a/recipe.py` | is a finished training the one that would be made now? |
| `scripts/h_a2a/analyze_tasks.py` | results tables, intervals and exact tests from one or several results folders |
| `scripts/h_a2a/failure_modes.py` | what went wrong in the failed rollouts: object tipped before the grasp, not lifted, something else knocked over, not released, misplaced |
| `scripts/h_a2a/reach_study.py` | does the hand go where the object is? hand at the grasp against the object's start, for demonstrations and rollouts |
| `scripts/h_a2a/demo_augment.py` | new training episodes from the demonstrations: new object positions, disturbed replays |
| `scripts/h_a2a/state_study.py` | the same policies on object poses instead of images: minutes per run on a CPU, for choosing what to train |
| `scripts/h_a2a/contact_study.py` | does the simulator hold an object as LIBERO recorded it? |
| `scripts/h_a2a/gripper_study.py` | several gripper networks on the same finished arm: what must the network see, what should it be asked |
| `scripts/h_a2a/hand_or_arm.py` | which part fails? the hand on an arm path that is known to work, the arm with fingers that switch at the right moment |
| `policies/h_a2a/h_a2a_v5_policy.py` | H-A2A v5: A2A for the arm, a separate network that follows the arm path for the gripper |
| `policies/h_a2a/h_a2a_v3_policy.py`, `h_a2a_v4_policy.py` | earlier attempts: late-switch training examples; one decoder for both |

### H-A2A v5: why the event head failed and what replaces it (2026-12-26)

v5 leaves A2A as it is, fingers included, and adds a small recurrent network that walks along the 8 proposed steps, sees the scene and
the measured fingers, and decides open or closed at every step. No gradient flows back, so the arm is A2A's by construction
(`tests/test_h_a2a_v5.py` checks that loss and gradients are identical). One checkpoint holds H-A2A (`_full`), two ablations
(`_scene`: without A2A's fingers, `_path`: arm path only), A2A (`_flow`), A2A-Th (`_flow_th`) and A2A-M (`_flow_motion`), all with the
same arm. The network learns the command that the finger motion of the demonstration shows (`gripper_labels: motion`); stored commands are
used as they are. Where a file has no commands, the arm network learns them too (`h_a2a_v5_commands`, next section). Until the evening of 2026-12-26 it learned "finger target < 0.02 m" instead, which gives the same labels wherever the
commands are right and late ones where they are lost: with the 0.02 rule a grasp comes 4 steps late on Bowl and 10 on Stove + Pan.

Checks behind it, with object poses instead of images (`state_study.py`, the last two rows `gripper_study.py`; 100 dev starts per run,
one run varies by about ± 0.04, p from exact McNemar tests over two runs):

| explanation for the failure of v1 to v3 | test | outcome |
| --- | --- | --- |
| the demonstrations contain no late switch and no recovery | four disturbed replays per demonstration as extra training data, gripper up to 16 steps late, arm targets disturbed (Stove + Pan) | not confirmed: v2b 0.60 → 0.57, A2A 0.88 → 0.78 |
| the gripper loss disturbs the arm | one decoder for arm and gripper (v4, Stove + Pan), gripper loss with weight 1 or 0.1 | confirmed: arm error on unseen expert episodes 25 against 18 mrad (A2A 20); success alone did not rise yet (0.71 and 0.75 against 0.73) |
| the head decides without seeing the proposed motion | the same finished arms, the gripper network with and without A2A's proposed fingers | confirmed on Bowl with recorded commands: 0.87 and 0.92 without, 0.95 and 0.96 with them (paired starts, p = 0.004); without them the hand sometimes never opens although the bowl is on the plate. No difference on Stove + Pan with corrected commands: 0.87, 0.91 and 0.86, 0.92 |
| "in how many steps is the next switch" is the wrong question | the same finished arms and inputs, the network asked that or "open or closed at each step" | not confirmed: 0.91, 0.97 against 0.95, 0.96 on Bowl (p = 0.45) and 0.91, 0.89 against 0.86, 0.92 on Stove + Pan (p = 0.84) |

| 100 dev starts, one number per training | H-A2A v2b | A2A | A2A-Th | **v5** | v5 `_scene` | v5 `_path` |
| --- | --- | --- | --- | --- | --- | --- |
| Stove + Pan (`stove_pan_firm`), 42 demonstrations | 0.72, 0.57, 0.80 | 0.86, 0.84, 0.91 | 0.86, 0.85, 0.91 | 0.89, 0.88, 0.93 | 0.88, 0.90, 0.88 | 0.86, 0.83, 0.89 |
| the same with new object positions, 209 episodes | 0.79, 0.64, 0.81 | 0.98, 0.92, 0.92 | 0.97, 0.92, 0.91 | 0.98, 0.97, 0.90 | 0.96, 0.99, 0.91 | 0.75, 0.93, 0.93 |
| Stove + Pan with the first finger contact, 34 demonstrations | 0.60, 0.61, 0.70 | 0.87, 0.87, 0.84 | 0.91, 0.83, 0.83 | 0.86, 0.92, 0.84 | 0.87, 0.91, 0.76 | 0.82, 0.89, 0.82 |
| Bowl, recorded commands, 36 demonstrations, labels from the 0.02 rule | 0.84 | 0.84, 0.82 | 0.92, 0.97 | 0.95, 0.96 | 0.87, 0.92 | 0.49, 0.75 |
| the same with labels from the finger motion | | 0.89, 0.88 | 0.90, 0.98 | 0.98, 1.00 | 0.95, 1.00 | 0.91, 0.96 |
| Bowl, corrected commands, the same 36 | 0.94 | 0.97, 0.95 | 0.97, 0.93 | 0.97, 0.98 | 0.96, 0.99 | 1.00, 0.93 |
| Stack Cube, stored commands, 300 demonstrations, 22,500 steps | 0.81 | 0.80, 0.86 | 0.81, 0.86 | 0.80, 0.86 | 0.80, 0.83 | 0.77, 0.85 |
| the same with the commands removed, labels from the 0.02 rule | | 0.00, 0.00 | 0.23, 0.28 | 0.25, 0.28 | 0.18, 0.25 | 0.11, 0.22 |
| the same with labels from the finger motion | | 0.00, 0.00 | 0.23, 0.28 | 0.68, 0.72 | 0.62, 0.60 | 0.70, 0.73 |

Means on `stove_pan_firm`: 0.70 for v2b, 0.87 for A2A, 0.87 for A2A-Th, 0.90 for v5; with new object positions 0.75, 0.94, 0.93 and 0.95.
The differences between the last three are within chance (same starts, three trainings, exact McNemar tests of v5 against the other
two: p = 0.14 to 0.68). The v2b values on Bowl come from all demonstrations of a version (37 and 47), the others from the shared 36.
In the first two runs with the first finger contact and on Bowl with recorded commands, the v5 network was fitted on the finished arm, in
all others together with it; the arm is the same either way. So v5 repairs the event head, does better than A2A when the commands are lost
and as well as A2A when they are right. Against A2A-Th it is clearly better only where the object is as wide as the threshold. On Bowl's own file the labels from the finger
motion give a small gain over A2A-Th of the same two trainings: 0.99 against 0.94 on average, 12 starts won and 2 lost (p = 0.013).

Two separate things go wrong on Stove + Pan: a finger comes down on the handle and tips the pan before the grasp, or the lifted pan hangs
down and knocks over the moka pot. The finger contact cures the second, new object positions (`--moved 4`) reduce the first, and only both
together raise the success. A2A and A2A-Th, three trainings, 600 rollouts per row (both share the arm, so these are three independent runs,
not six; the contact named holds for training data and evaluation):

| Stove + Pan | success | pan tipped before the grasp | never lifted | moka pot knocked over after the grasp | other |
| --- | --- | --- | --- | --- | --- |
| first finger contact, 34 demonstrations | 0.86 | 48 | 1 | 36 | 0 |
| the same with new object positions, 161 episodes | 0.88 | 32 | 2 | 38 | 0 |
| `stove_pan_firm`, 42 demonstrations | 0.87 | 46 | 14 | 12 | 5 |
| the same with new object positions, 209 episodes | 0.94 | 24 | 3 | 8 | 3 |

The hard starts are those with the pan close to the moka pot. In the quarter of the starts with the smallest gap the success is 0.73 with 42
demonstrations and 0.87 with new object positions, in the quarter with the largest gap 0.96 with both.

Tried and dropped, all with object poses: executing fewer than 8 steps before the next prediction (A2A 0.74 with 4 steps, 0.54 with 2,
against 0.83 with 8); noise on the history as in A2A-Noise (no clear gain); an arm trained without the fingers in the flow (Stove + Pan
0.79, against 0.86 for A2A of the same seed); drawing windows with a gripper switch four times as often (A2A 0.88 against 0.86);
an arm that also predicts the joints of the next grasp or release (0.88 against 0.86, Stove + Pan, one seed).

### Without the commands the arm suffers too (2026-12-27)

Plan `lost_commands`: the first trainings with camera images on data without commands on Stack Cube and Stove + Pan. One training per task, 100
dev starts, all four from the same checkpoint. In this H-A2A only the gripper network learns the commands:

| commands removed, camera images | A2A | A2A-Th | H-A2A | motion rule, no network |
| --- | --- | --- | --- | --- |
| Stack Cube, `stack_cube_near`, 92 demonstrations | 0.00 | 0.00 | 0.91 | 0.89 |
| Stove + Pan, `stove_pan_firm`, 42 demonstrations | 0.00 | 0.79 | 0.63 | 0.72 |

On Stove + Pan 35 of the 37 failures begin with a grasp that does not lift the pan, with the hand about 1 cm off along the handle. The gripper
network is not the reason. With object poses in the place of images the parts can be exchanged between a training with the right commands and
one without (100 dev starts each):

| | gripper network from the right commands | from the finger motion |
| --- | --- | --- |
| arm network trained with the right commands | 0.89 | 0.89 |
| arm network trained on finger positions | 0.76 | 0.75 |

A2A learns joints and fingers in one flow, so finger targets that are measured positions also change where the arm goes. The remedy is to
teach the commands to the whole policy: `h_a2a_v5_commands`. Stove + Pan, commands removed, object poses (`state_study.py run --lost --commands`),
100 dev starts, one number per training:

| | success |
| --- | --- |
| as the file is: A2A-Th | 0.78, 0.75 |
| only the gripper network learns the commands (`h_a2a_v5_full`) | 0.75, 0.70 |
| **arm and gripper network learn them (`h_a2a_v5_commands_full`)** | 0.91, 0.78, 0.92 |
| the same without the gripper network (`h_a2a_v5_commands_flow`) | 0.86, 0.79, 0.93 |
| for comparison, trained with the right commands (`h_a2a_v5_full`) | 0.89, 0.88, 0.93 |

Bowl and `stack_cube_near` lose nothing by it: 0.99 and 0.96 with one training each (without the gripper network 0.98 and 0.98), against 0.98
and 0.98 when only the gripper network learns the commands.

So the gain comes from the commands in the data and not from the gripper network: an A2A that is given the recovered commands does as well.

### What limits the success (2026-12-26)

A rollout can only succeed if the arm reaches the object and the target, whatever moves the fingers. `hand_or_arm.py` runs the arm of a
policy with fingers that switch when the arm has arrived. With object poses, 100 dev starts (97 on Stack Cube), one number per training:

| | A2A | A2A-Th | A2A-M | v5 | the same arm with a hand that always switches in time |
| --- | --- | --- | --- | --- | --- |
| Bowl, recorded commands, labels from the finger motion | 0.89, 0.88 | 0.90, 0.98 | 1.00, 1.00 | 0.98, 1.00 | 0.99, 0.99 |
| Stack Cube, stored commands | 0.80, 0.86 | 0.81, 0.86 | 0.84, 0.87 | 0.80, 0.86 | 0.82, 0.86 |
| Stack Cube, commands removed, labels from the finger motion | 0.00 | 0.23 | 0.70 | 0.68 | 0.69 |

- **What is left to gain is up to the arm.** v5 is as good as a hand that never errs, in every row, and the arm is the same in all columns.
- **A2A-M needs no network and does as well as v5.** The gain comes from reading the command off the finger motion. What the network adds is
  that it needs no rule at run time; what it costs is a training. Do not present the network itself as the reason for the gain.

On Stove + Pan with camera images (first check on Colab, right commands, four trainings, 100 dev starts each, the same arm three times) A2A
reaches 0.89, 0.89, 0.95 and 0.83, A2A-Th 0.84, 0.93, 0.96 and 0.90, v5 0.85, 0.92, 0.93 and 0.89 (the last two trainings with `--moved 4`).
Paired over the 400 starts no two of them differ (exact McNemar, p = 0.35 to 0.78). Of the 122 failures, 75 lifted the pan and lost or
misplaced it later, 31 never lifted it and would not have with any other closing moment either, 16 would have with another one
(`failure_modes.py`). A pan that tips before the grasp proves nothing about the arm: it does so in 51 of 160 successes too.

## Status of the first stage (2026-12-23)

| Stage | State | Numbers |
| --- | --- | --- |
| Method code (labels, oversampling, H-A2A policy, variants) | done | `tests/` |
| Environment on WSL2 + RTX 4050 6 GB | done | MuJoCo 3.5.0, dm-control 1.0.37, fp16 |
| Pick-Place Bowl data | done | 50 demos → 39 replay → 34 release; 87.8% of windows have no switch (proposal: 88%) |
| Smoke test (train → checkpoint → sim rollouts) | passed | A2A and H-A2A, ~15 ms per policy call |
| **Tier 1 training, Pick-Place Bowl** | **done** | A2A and H-A2A × seeds 0–4, 30 epochs, 4,110 optimizer steps each, ~72 min/run |
| Evaluation code (held-out states, offline diagnostic, release-aware rollouts, A2A-Th, results table + permutation test) | done | `eval_check.sh` passed; 3 parallel runs = 2.7× faster |
| **Tier 2 Pick-Place Bowl: h_a2a_rho1, h_a2a_fullhist, a2a_bce, a2a_os (seeds 0, 1) + evaluation** | **done** | results below, `docs/h_a2a/eval_tier2_bowl/` |
| **Tier 1 evaluation, Pick-Place Bowl** | **done** | 20 runs, 1,750 episodes, ~3.5 h with `JOBS=3`; results below and in `docs/h_a2a/eval_tier1_bowl/` |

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
- v2b reduces the memorisation: from 0.24 to 0.69. No significant difference to A2A (p = 0.73, five seeds, which does
  not show that they are equal), with a third of its seed-to-seed spread; 2.50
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
python -m pytest tests -q                         # 212 passed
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

1. The main training (`PLANS`, notebook), one task per person, test states, results in `main_training`: running.
2. Analysis: `analyze_tasks.py` (success per seed with intervals, exact tests, hand and arm by themselves), `failure_modes.py`, latency alone.
3. Report (IEEE, English), slides, video.
