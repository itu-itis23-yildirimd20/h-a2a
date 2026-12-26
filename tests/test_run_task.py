"""The training queue: every version of the data has its own checkpoints, and the shared-demonstrations subset is right."""

import json
import pathlib
import sys
import threading
import time

import numpy as np
import pytest
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/h_a2a"))
import run_task  # noqa: E402


def make_data(path, kept, lengths):
    """Demonstration i fills its rows with the value i."""
    demos = [{"demo": i, "steps": n, "success_any": True, "kept": i in kept} for i, n in enumerate(lengths)]
    values = np.concatenate([np.full(n, i) for i, n in enumerate(lengths) if i in kept])
    root = zarr.group(str(path))
    data = root.create_group("data")
    data.create_dataset("state", data=np.repeat(values[:, None], 9, 1).astype(np.float32))
    data.create_dataset("head_camera", data=np.broadcast_to(values[:, None, None, None], (len(values), 3, 4, 4)).astype(np.uint8))
    root.create_group("meta").create_dataset("episode_ends", data=np.cumsum([n for i, n in enumerate(lengths) if i in kept]))
    path.with_suffix(".json").write_text(json.dumps({"kept": len(kept), "frames": len(values), "demos": demos}))
    return path


def test_common_subset_keeps_the_demonstrations_of_both_versions(tmp_path):
    a = make_data(tmp_path / "a.zarr", {0, 2, 3}, [4, 5, 6, 7])
    b = make_data(tmp_path / "b.zarr", {0, 1, 3}, [4, 5, 6, 7])
    out = zarr.open(str(run_task.common_subset(a, b, tmp_path / "c.zarr")), "r")
    assert out["meta/episode_ends"][:].tolist() == [4, 11]
    assert out["data/state"][:, 0].tolist() == [0] * 4 + [3] * 7
    assert out["data/head_camera"][:, 0, 0, 0].tolist() == [0] * 4 + [3] * 7
    assert out["data/state"].dtype == np.float32 and out["data/head_camera"].dtype == np.uint8
    info = json.loads((tmp_path / "c.json").read_text())
    assert info["kept"] == 2 and [r["demo"] for r in info["demos"] if r["kept"]] == [0, 3]


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """run_task.main with training and evaluation replaced by notes of what was asked for."""
    trained, evaluated = [], []

    def fake_sh(cmd, log=None, env=None, watch=None):
        if "--ckpt" in cmd:  # a rollout of the quick check before the training
            out = pathlib.Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True)
            (out / "episodes.jsonl").write_text(json.dumps({"steps": 1, "wall_s": 1, "sim_ms_mean": 1}) + "\n")
            evaluated.append(("preflight", out.name, pathlib.Path(cmd[cmd.index("--ckpt") + 1]).read_text()))
            return
        out = pathlib.Path(next(x for x in cmd if str(x).startswith("hydra.run.dir=")).split("=", 1)[1])
        option = {k: next(x for x in cmd if f"{k}=" in str(x)).split("=")[1] for k in ("zarr_path", "num_epochs", "seed")}
        trained.append((pathlib.Path(option["zarr_path"]).stem, option["num_epochs"], env["policy_name"], option["seed"]))
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        (out / "checkpoints" / f"{option['num_epochs']}.ckpt").write_text(str(trained[-1]))
        log.write_text("Training epoch 0: 98%| 59/60 [00:12<00:00, 4.90it/s, loss=0.1]")

    monkeypatch.setattr(run_task, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(run_task, "sh", fake_sh)
    monkeypatch.setattr(run_task, "slim_checkpoint", lambda src, dst: dst.write_text(src.read_text()))
    monkeypatch.setattr(run_task, "get_data", lambda task, gripper, store, jobs, moved=0, lost=False: tmp_path / f"{task}_{gripper}{moved or ''}{'_lost' * lost}.zarr")
    monkeypatch.setattr(run_task, "common_subset", lambda src, other, dst: dst)
    monkeypatch.setattr(run_task, "known_starts", lambda task, args: [3, 4])
    monkeypatch.setattr(
        run_task, "evaluate", lambda task, name, seed, ckpt, options, store, args, part=None: evaluated.append((args.data, " ".join([name, *options, *[f"{part} alone"] * bool(part)]), ckpt.read_text()))
    )

    def go(*argv):
        monkeypatch.setattr(sys, "argv", ["run_task.py", "--store", str(tmp_path / "store"), *argv])
        run_task.main()

    return go, trained, evaluated, tmp_path / "store"


def test_every_data_version_trains_its_own_checkpoint(queue):
    """One session runs several versions in a row; none may pick up the checkpoint or the episodes of another."""
    go, trained, evaluated, store = queue
    versions = [["motion"], ["recorded"], ["motion", "--common", "recorded"], ["recorded", "--common", "motion"], ["motion", "--epochs", "90"], ["motion", "--moved", "4"], ["motion", "--lost"]]
    for v in versions * 2:  # the second round finds everything finished
        go("--task", "bowl", "--methods", "a2a", "--seeds", "0", "--gripper", *v)
    assert len(trained) == len(set(trained)) == 7
    assert len({name for name, _, _ in evaluated}) == 7
    assert len({(name, ckpt) for name, _, ckpt in evaluated}) == 7  # each version always sees its own checkpoint
    assert {p.name for p in (store / "runs").iterdir()} == {"bowl", "bowl_recorded", "bowl_motion_common", "bowl_recorded_common", "bowl_90ep", "bowl_moved4", "bowl_lost"}


def test_one_training_of_v5_is_evaluated_as_five_policies(queue):
    go, trained, evaluated, _ = queue
    go("--task", "stove_pan", "--methods", "h_a2a_v5", "h_a2a_v2b", "--seeds", "3")
    assert [m for _, _, m, _ in trained] == ["h_a2a_v5", "h_a2a_v2b"]
    assert [e for _, e, _ in evaluated] == [
        *(f"h_a2a_v5_{x} --gripper_output {x}" for x in ("full", "scene", "path", "flow")),
        "h_a2a_v5_flow_th --gripper_output flow --gripper_threshold", "h_a2a_v5_flow_motion --gripper_output flow --gripper_motion", "h_a2a_v2b",
    ]
    assert len({ckpt for _, _, ckpt in evaluated[:6]}) == 1


@pytest.mark.parametrize("task, arm", [("bowl", ["h_a2a_v5_flow"]), ("stove_pan_firm", [])])  # Stove + Pan has two grasps
def test_hand_and_arm_by_themselves(queue, task, arm):
    go, trained, evaluated, _ = queue
    go("--task", task, "--methods", "h_a2a_v5", "h_a2a_v2b", "--seeds", "3", "--alone", "hand", "arm")
    tried = {part: [e.split()[0] for _, e, _ in evaluated if e.endswith(f"{part} alone")] for part in ("hand", "arm")}
    assert tried["hand"] == ["h_a2a_v5_full", "h_a2a_v5_flow", "h_a2a_v5_flow_th", "h_a2a_v5_flow_motion", "h_a2a_v2b"]
    assert tried["arm"] == arm and len(trained) == 2 and len(evaluated) == 7 + 5 + len(arm)


def test_plans_run_every_part_seed_by_seed(queue):
    go, trained, evaluated, store = queue
    go("--plan", "bowl", "--seeds", "0", "1")
    right, lost = "h_a2a_bowl_motion_common_recorded", "h_a2a_bowl_recorded_common_motionlabels_motion"
    assert [(d, m, s) for d, _, m, s in trained] == [(d, m, s) for s in "01" for d, m in ((right, "h_a2a_v5"), (right, "h_a2a_v2b"), (lost, "h_a2a_v5"))]
    assert {e for _, e, _, _ in trained} == {"30"} and len(evaluated) == 2 * (6 + 1 + 6)
    trained.clear()
    go("--plan", "stove_pan", "--seeds", "0")
    go("--plan", "stack_cube_wide", "--seeds", "0", "--methods", "h_a2a_v5")
    firm, near = "stove_pan_firm_motion", "stack_cube_near_motion_lost"
    assert trained == [(d, e, "h_a2a_v5", "0") for d, e in ((firm, "30"), (firm + "_lost", "30"), (near, "30"), ("stack_cube_300_motion", "90"))]
    assert {p.name for p in (store / "runs").iterdir()} == {"bowl_motion_common", "bowl_recorded_common_motionlabels", "stove_pan_firm", "stove_pan_firm_lost", "stack_cube_near_lost", "stack_cube_300_90ep"}


def test_a_part_of_a_plan_can_ask_for_fewer_seeds_and_methods(queue):
    go, trained, evaluated, _ = queue
    go("--plan", "stack_cube")  # asked for: all methods, seeds 0 to 4
    right, lost = "stack_cube_near_motion", "stack_cube_near_motion_lost"
    assert trained == [(d, "30", "h_a2a_v5", s) for s in "01234" for d in (right, lost) if (d, s) != (lost, "0")]
    assert {d for d, _, _ in evaluated} == {"stack_cube_near", "stack_cube_near_lost"}


HANDS = [f"h_a2a_v5_{x}" for x in ("full", "flow", "flow_th", "flow_motion")]


@pytest.mark.parametrize("overlap", [[], ["--overlap"]])
def test_one_training_per_task_without_commands(queue, overlap):
    go, trained, evaluated, _ = queue
    data = ["stack_cube_near_motion_lost", "stove_pan_firm_motion_lost"]
    names = ["stack_cube_near_lost", "stove_pan_firm_lost"]
    go("--plan", "lost_commands", "--split", "dev", *overlap)  # asked for: all methods, seeds 0 to 4
    assert trained == [(d, "30", "h_a2a_v5", "0") for d in data]
    assert [(d, e.split()[0]) for d, e, _ in evaluated] == [(d, h) for d in names for h in HANDS]
    assert [ckpt for _, _, ckpt in evaluated] == [str(t) for t in trained for _ in HANDS]  # every rollout uses the training of its own data
    evaluated.clear()
    go("--plan", "lost_commands", "--split", "dev", "--alone", "hand", *overlap)  # tried first, with the same trainings
    assert [(d, e.split()[0], e.endswith("hand alone")) for d, e, _ in evaluated] == [(d, h, alone) for d in names for alone in (True, False) for h in HANDS]
    assert len(trained) == 2


def test_overlap_trains_while_the_last_training_is_tried_out(queue, monkeypatch):
    """The second training starts although the rollouts of the first are not finished; an error in them still ends the run."""
    go, trained, evaluated, _ = queue
    second, train = threading.Event(), run_task.train

    def fake_train(task, *args):
        if trained:
            second.set()
        return train(task, *args)

    def fake_evaluate(task, name, *args):
        assert second.wait(10), "the second training waits for the rollouts of the first"
        if name.endswith("_motion"):
            sys.exit("FAILED")

    monkeypatch.setattr(run_task, "train", fake_train)
    monkeypatch.setattr(run_task, "evaluate", fake_evaluate)
    with pytest.raises(SystemExit, match="FAILED"):
        go("--plan", "lost_commands", "--overlap")
    assert len(trained) >= 2


def test_preflight_tries_every_policy_of_every_part(queue):
    go, trained, evaluated, store = queue
    whole = ["h_a2a_v5_full", "h_a2a_v5_scene", "h_a2a_v5_path", "h_a2a_v5_flow", "h_a2a_v5_flow_th", "h_a2a_v5_flow_motion", "h_a2a_v2b"]
    go("--plan", "bowl", "--seeds", "0", "--preflight")
    assert sorted(n for _, n, _ in evaluated) == sorted(f"eval_{x}" for x in [*whole, *whole[:-1]])  # v2b is only in the first part
    evaluated.clear()
    go("--plan", "stack_cube_wide", "--seeds", "0", "--preflight", "--alone", "hand", "arm")
    hands = [x + "_hand" for x in whole if x not in ("h_a2a_v5_scene", "h_a2a_v5_path")]
    assert sorted(n for _, n, _ in evaluated) == sorted(f"eval_{x}" for x in [*whole, *hands, "h_a2a_v5_flow_arm"])
    evaluated.clear()
    go("--plan", "lost_commands", "--preflight", "--alone", "hand", "--overlap")  # the data of the other parts come later
    assert sorted(n for _, n, _ in evaluated) == sorted(f"eval_{x}{part}" for x in HANDS for part in ("", "_hand"))
    assert not store.exists()  # nothing of the check counts as a result


def test_the_first_rollout_of_the_preflight_runs_by_itself(queue, monkeypatch):
    """It downloads the objects of the task; two processes that do that at the same time stop each other."""
    go, _, _, _ = queue
    running, sh, together = [], run_task.sh, []

    def slow_sh(cmd, *args, **kw):
        if "evaluate_task.py" not in str(cmd[1]):
            return sh(cmd, *args, **kw)
        running.append(1)
        time.sleep(0.05)
        together.append(len(running))
        sh(cmd, *args, **kw)
        running.pop()

    monkeypatch.setattr(run_task, "sh", slow_sh)
    go("--plan", "stack_cube", "--seeds", "0", "--preflight", "--eval_jobs", "3")
    assert together[0] == 1 and max(together) > 1


def test_speed_is_read_from_the_progress_bar(tmp_path):
    log = tmp_path / "train.log"
    bar = ["Training epoch 0:   1%| | 1/60 [00:17<43:31, 17.07s/it, loss=4.21]", "Training epoch 0:  90%|█████████ | 54/60 [00:27<00:01, 4.00it/s, loss=0.17]"]
    log.write_text("\r".join([*bar, "Validation epoch 0:  50%|█████ | 1/2 [00:00<00:00, 9.00it/s]"]) + "\n")
    assert run_task.seconds_per_step(log) == 0.25
    log.write_text(bar[0])
    assert run_task.seconds_per_step(log) == 17.07
    log.write_text("Training epoch 0:   0%| | 0/60 [00:00<?, ?it/s]")
    assert np.isnan(run_task.seconds_per_step(log))


TRAINING = """
import json, pathlib, sys, time
with open(sys.argv[1], "w", buffering=1) as f:
    for epoch in range(30):
        time.sleep(0.02)
        f.write(json.dumps({"train_loss": 1.0, "global_step": epoch, "epoch": epoch, "lr": 1e-4}) + "\\n")
sys.exit(int(sys.argv[2]))
"""


def test_a_running_training_says_how_far_it_is(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_task, "POLL", 0.01)
    steps = tmp_path / "logs.json.txt"
    run_task.sh([sys.executable, "-c", TRAINING, steps, "0"], tmp_path / "train.log", watch=run_task.Progress(steps, 30))
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and all("of 30, about 0 min left" in x for x in lines)
    assert [int(x.split("epoch ")[1].split()[0]) // 10 for x in lines] == [1, 2]


def test_time_left_counts_from_the_first_step(tmp_path, monkeypatch, capsys):
    now = [1000.0]
    monkeypatch.setattr(run_task.time, "time", lambda: now[0])
    steps = tmp_path / "logs.json.txt"
    progress = run_task.Progress(steps, 90)
    progress()  # the data are being loaded, no log yet
    for minutes, epoch in ((10, 0), (15, 5), (40, 30), (41, 31)):
        now[0] = 1000.0 + 60 * minutes
        with open(steps, "a") as f:
            f.write(json.dumps({"train_loss": 1.0, "epoch": epoch}) + "\n")
        progress()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].endswith("epoch 30 of 90, about 60 min left")


def test_a_failed_command_shows_its_log_and_stops(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_task, "POLL", 0.01)
    with pytest.raises(SystemExit, match="FAILED \\(3\\)"):
        run_task.sh([sys.executable, "-c", "import sys; print('the reason'); sys.exit(3)"], tmp_path / "x.log")
    assert "the reason" in capsys.readouterr().out


def test_data_are_copied_to_a_store_that_does_not_exist_yet(monkeypatch, tmp_path):
    zarr = tmp_path / "data_policy" / "h_a2a_bowl_motion.zarr"

    def collect(cmd, log):
        zarr.mkdir()
        zarr.with_suffix(".json").write_text(json.dumps({"kept": 1, "replayed": 1, "episodes": 1, "frames": 1}))

    monkeypatch.setattr(run_task, "ROOT", tmp_path)
    monkeypatch.setattr(run_task, "sh", collect)
    store = tmp_path / "new" / "store"
    assert run_task.get_data("bowl", "motion", store, 1) == zarr
    assert (store / "data" / "bowl_motion.zarr.tar").exists()
