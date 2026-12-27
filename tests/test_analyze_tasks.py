"""Statistics of the three-task results table."""

import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "h_a2a"))

from analyze_tasks import by_start, compare, interval, load, mcnemar, parts, report, sign_flip_test, summary, trained, trainings  # noqa: E402


def rows(successes, n=100):
    return [
        {"episode": i, "success_release_aware": i < successes, "failure": None if i < successes else "grasp_miss", "n_gripper_switches": 2, "policy_ms_replan_mean": 10.0}
        for i in range(n)
    ]


def write(store, task, method, seed, successes, split="test"):
    d = store / "eval" / task / method / f"seed{seed}" / split
    d.mkdir(parents=True)
    (d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(rows(successes))))


def test_sign_flip_reaches_its_smallest_p_with_five_seeds():
    d, p = sign_flip_test([0.5, 0.6, 0.7, 0.5, 0.6], [0.9, 0.9, 0.9, 0.9, 0.9])
    assert d == pytest.approx(0.32) and p == pytest.approx(2 / 32)
    assert sign_flip_test([0.5, 0.6], [0.6, 0.5])[1] == 1.0


def test_interval_covers_the_mean_and_shrinks_without_spread():
    wide = interval({s: rows(k) for s, k in enumerate((10, 50, 90))})
    tight = interval({s: rows(50) for s in range(3)})
    assert wide[0] < 0.5 < wide[1] and tight[0] < 0.5 < tight[1]
    assert tight[1] - tight[0] < wide[1] - wide[0]
    np.testing.assert_allclose(interval({0: rows(100), 1: rows(100)}), [1.0, 1.0])


def test_report_from_two_folders_and_duplicate_runs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for s in range(5):
        write(a, "bowl", "a2a", s, 40 + s)
        write(a, "bowl", "a2a_th", s, 80 + s)
        write(b, "bowl", "h_a2a_v3", s, 90 + s)
    data = load([a, b], "test")
    assert [r["episode"] for r in data["bowl"]["a2a"][0]][:3] == [0, 1, 2]
    assert compare(data["bowl"], "a2a", "h_a2a_v3")[2:] == (pytest.approx(2 / 252), "permutation")
    assert compare(data["bowl"], "a2a", "a2a_th")[2:] == (pytest.approx(2 / 32), "sign flip")
    text = report(data)
    assert "| a2a | 0.420 ± 0.016 |" in text and "| h_a2a_v3 − a2a | +0.500 | +0.40 to +0.60 | 0.008 | permutation |" in text
    write(b, "bowl", "a2a", 0, 1)
    with pytest.raises(AssertionError, match="twice"):
        load([a, b], "test")


def test_data_versions_are_compared_method_by_method(tmp_path):
    for s in range(5):
        write(tmp_path, "bowl_recorded_common", "a2a", s, 40 + s)
        write(tmp_path, "bowl_motion_common", "a2a", s, 90 + s)
        write(tmp_path, "bowl_recorded_common", "a2a_th", s, 90 + s)  # no counterpart yet
        write(tmp_path, "stack_cube_300_lost_90ep", "h_a2a_v5_full", s, 20 + s)
        write(tmp_path, "stack_cube_300_90ep", "h_a2a_v5_full", s, 70 + s)
        write(tmp_path, "bowl_recorded_common_motionlabels", "h_a2a_v5_full", s, 30 + s)
        write(tmp_path, "bowl_motion_common", "h_a2a_v5_full", s, 60 + s)
    text = report(load([tmp_path], "test"))
    assert "| bowl | h_a2a_v5_full | +0.300 |" in text
    assert "| bowl | a2a | +0.500 | +0.40 to +0.60 | 0.008 | permutation |" in text and "| bowl | a2a_th |" not in text
    assert "| stack_cube_300_90ep | h_a2a_v5_full | +0.500 |" in text


def test_policies_of_one_checkpoint_are_compared_in_pairs(tmp_path):
    methods = {"a2a_th": "a2a", "a2a_motion": "a2a", "h_a2a_v2b": "h_a2a_v2b", "h_a2a_v5_full": "h_a2a_v5", "h_a2a_v5_flow_th": "h_a2a_v5",
               "h_a2a_v5_flow_motion": "h_a2a_v5", "h_a2a_v5_noise_path": "h_a2a_v5_noise", "h_a2a_v5_commands_full": "h_a2a_v5_commands", "h_a2a_v5_commands_flow": "h_a2a_v5_commands"}
    assert {m: trained(m) for m in methods} == methods
    for s, k in enumerate((30, 50, 70, 80, 90)):  # the trainings differ a lot, the two policies of each only by 5
        write(tmp_path, "bowl", "h_a2a_v5_flow", s, k)
        write(tmp_path, "bowl", "h_a2a_v5_full", s, k + 5)
        write(tmp_path, "bowl", "h_a2a_v2b", s, k + 5)
    runs = load([tmp_path], "test")["bowl"]
    pair, separate = (compare(runs, "h_a2a_v5_flow", m) for m in ("h_a2a_v5_full", "h_a2a_v2b"))
    assert pair[0] == pytest.approx(0.05) and separate[0] == pytest.approx(0.05)
    assert (pair[3], separate[3]) == ("sign flip", "permutation")
    assert 0 < pair[1][0] and separate[1][0] < 0 < separate[1][1]
    assert "| h_a2a_v5_full − h_a2a_v5_flow | +0.050 |" in report({"bowl": runs})


def row(text, start):
    return next([x.strip() for x in line.strip("|").split("|")] for line in text.splitlines() if line.startswith(start))


def test_the_tables_of_the_report_name_every_policy_right(tmp_path):
    """H-A2A is another training where the commands are lost. The one that learned the file as it is may not take its place."""
    rates = {
        "stack_cube_near": {"h_a2a_v5_full": 96, "h_a2a_v5_flow": 95, "h_a2a_v5_flow_th": 94, "h_a2a_v5_flow_motion": 93, "h_a2a_v5_scene": 92, "h_a2a_v5_path": 91},
        "stack_cube_near_lost": {"h_a2a_v5_full": 63, "h_a2a_v5_flow": 0, "h_a2a_v5_flow_th": 10, "h_a2a_v5_flow_motion": 61, "h_a2a_v5_scene": 59, "h_a2a_v5_path": 58,
                                 "h_a2a_v5_commands_full": 90, "h_a2a_v5_commands_scene": 89, "h_a2a_v5_commands_path": 88, "h_a2a_v5_commands_flow": 87},
    }
    for data, methods in rates.items():
        for m, k in methods.items():
            for s in range(5):
                write(tmp_path, data, m, s, k)
    for m, k in (("h_a2a_v5_full", 70), ("h_a2a_v5_flow", 2)):
        write(tmp_path, "bowl_recorded_common", m, 0, k)  # the training of H-A2A is still missing here
    write(tmp_path, "bowl_motion_common", "h_a2a_v5_full", 0, 99)
    text = summary(load([tmp_path], "test"))
    main, parts_of = text.split("# Lost commands")
    assert row(main, "| stack_cube_near |")[1:5] == ["right", "95.0 ± 0.0 (5)", "94.0 ± 0.0 (5)", "96.0 ± 0.0 (5)"]
    assert row(main, "| stack_cube_near_lost |")[1:5] == ["lost", "0.0 ± 0.0 (5)", "10.0 ± 0.0 (5)", "90.0 ± 0.0 (5)"]
    assert "p = 0.062" in row(main, "| stack_cube_near |")[5] and row(main, "| stack_cube_near_lost |")[5].startswith("+90.0 [") and "p = 0.008" in row(main, "| stack_cube_near_lost |")[5]
    assert row(main, "| bowl_recorded_common |")[1:] == ["lost", "2.0 (1)", "", "", "", ""] and row(main, "| bowl_motion_common |")[1:5] == ["right", "", "", "99.0 (1)"]
    assert [float(x.split(" ")[0]) for x in row(parts_of, "| stack_cube_near_lost |")[1:]] == [0, 61, 63, 87, 90, 89, 88] and "| stack_cube_near |" not in parts_of
    order = [line.split("|")[1].strip() for line in main.splitlines()[4:] if line.startswith("|")]
    assert order == ["bowl_motion_common", "bowl_recorded_common", "stack_cube_near", "stack_cube_near_lost"]
    assert "| stack_cube_near | h_a2a_v5_commands_full | +0.060 |" in report(load([tmp_path], "test"))  # against H-A2A on the data with commands


def test_hand_and_arm_stand_next_to_the_whole_policy(tmp_path):
    for s in (0, 1):
        for m, whole, hand in (("h_a2a_v5_full", 70, 99), ("h_a2a_v5_flow", 0, 1), ("h_a2a_v5_path", 60, None), ("h_a2a_v2b", 50, 80)):
            write(tmp_path, "stack_cube_300_lost_90ep", m, s, whole)
            if hand:
                write(tmp_path, "stack_cube_300_lost_90ep", m, s, hand, "test_hand")
        write(tmp_path, "stack_cube_300_lost_90ep", "h_a2a_v5_flow", s, 72, "test_arm")
    data, hand, arm = (load([tmp_path], x) for x in ("test", "test_hand", "test_arm"))
    assert sorted(data["stack_cube_300_lost_90ep"]) == ["h_a2a_v2b", "h_a2a_v5_flow", "h_a2a_v5_full", "h_a2a_v5_path"]  # the splits stay apart
    text = parts(data, hand, arm)
    for row in ("h_a2a_v5_full | 0.700 | 0.990 | 0.720", "h_a2a_v5_flow | 0.000 | 0.010 | 0.720", "h_a2a_v5_path | 0.600 |  | 0.720", "h_a2a_v2b | 0.500 | 0.800 |  |"):
        assert f"| stack_cube_300_lost_90ep | {row}" in text


def test_single_trainings_are_compared_start_by_start(tmp_path):
    assert mcnemar([1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0]) == (6, 0, pytest.approx(2 / 64))
    assert mcnemar([1, 0], [0, 1]) == (1, 1, 1.0) and mcnemar([1, 0], [1, 0]) == (0, 0, 1.0)
    for method, hand, whole in (("full", 93, 90), ("flow", 0, 5), ("flow_th", 88, 90)):  # no _flow_motion
        write(tmp_path, "bowl_lost", f"h_a2a_v5_{method}", 0, hand, "dev_hand")
        write(tmp_path, "bowl_lost", f"h_a2a_v5_{method}", 0, whole, "dev")
    text = by_start(load([tmp_path], "dev"), load([tmp_path], "dev_hand"))
    whole, hand = (line.split() for line in text.splitlines() if "bowl_lost" in line)
    note = "(H-A2A: only the hand learned the commands)".split()
    assert hand == "bowl_lost 0.00 0.88 0.93 +93 -0, p < 0.001 +5 -0, p = 0.062".split() + note
    assert whole == "bowl_lost 0.05 0.90 0.90 +85 -0, p < 0.001 +0 -0, p = 1.000".split() + note
    write(tmp_path, "bowl_lost", "a2a", 0, 5, "dev")
    write(tmp_path, "stove_pan_firm", "a2a", 0, 5, "dev")  # an experiment without H-A2A has no line
    only_whole = by_start(load([tmp_path], "dev"), {})
    assert "hand alone" not in only_whole and "stove_pan_firm" not in only_whole and " ".join(whole) in " ".join(only_whole.split())
    write(tmp_path, "bowl_lost", "h_a2a_v5_commands_full", 0, 95, "dev")
    assert next(x for x in by_start(load([tmp_path], "dev"), {}).splitlines() if "bowl_lost" in x).split() == "bowl_lost 0.05 0.90 0.95 +90 -0, p < 0.001 +5 -0, p = 0.062".split()


def test_trainings_that_do_not_belong_together_are_named(tmp_path):
    def card(data, method, seed, **change):
        f = tmp_path / "runs" / data / method / f"seed{seed}" / "card.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        settings = {"train_config.training_params.seed": seed, "train_config.optimizer.lr": change.pop("lr", 1e-4)}
        base = {"code": "abc", "gpu": "A100", "used_again_from": None, "data_sha256": data, "episodes": 2, "demonstrations": [0, 1], "settings": settings}
        f.write_text(json.dumps(base | change))

    assert trainings([tmp_path]) == ""  # folders from before the cards
    for data in ("pan", "pan_lost", "bowl_motion_common", "bowl_recorded_common"):
        for seed in (0, 1):
            card(data, "h_a2a_v5", seed)
    card("pan", "h_a2a_v5", 0, used_again_from="old", gpu="L4")
    text = trainings([tmp_path])
    assert "| pan | 2 | h_a2a_v5 | 0 1 | 1 | abc | A100, L4 |" in text and "only the seed differs" in text and "!!" not in text
    f = tmp_path / "runs/pan_lost/h_a2a_v5/seed1/card.json"  # made after a setting was added, seed 0 before: no difference
    c = json.loads(f.read_text())
    f.write_text(json.dumps(c | {"settings": c["settings"] | {"dataset_config.finger_targets": "recorded"}}))
    assert "!!" not in trainings([tmp_path])
    f.write_text(json.dumps(c | {"settings": c["settings"] | {"dataset_config.finger_targets": "commands"}}))
    assert "!! pan_lost h_a2a_v5: the trainings have different settings" in trainings([tmp_path])
    card("pan", "h_a2a_v5", 1, lr=2e-4)
    card("pan_lost", "h_a2a_v5", 1, data_sha256="other")
    for seed in (0, 1):
        card("bowl_recorded_common", "h_a2a_v5", seed, demonstrations=[0, 2])
    text = trainings([tmp_path])
    for wrong in ("pan h_a2a_v5: the trainings have different settings", "pan_lost: not all trainings used the same data", "bowl_motion_common and bowl_recorded_common: not the same demonstrations"):
        assert f"!! {wrong}" in text
    assert text.count("!!") == 3
