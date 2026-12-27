"""
Tables for the report from the results folder that run_task.py fills (one folder or several, e.g. one per team member):

    python scripts/h_a2a/analyze_tasks.py --store <folder> [<folder> ...] --out docs/h_a2a/three_tasks

First the tables of the report: A2A, A2A-Th and H-A2A on every task, with and without gripper commands, and what each part of H-A2A adds
where the commands are lost. The names in the results folders do not say which policy that is: on data without commands H-A2A is the training
"h_a2a_v5_commands", on data with commands "h_a2a_v5" (run_task.py). Only this script makes that choice, in ours().

Then per task and method: success per seed, mean and standard deviation over seeds, a 95% interval, failure types, gripper switches
and policy time, and the success of the hand and of the arm by themselves (hand_or_arm.py) where run_task.py --alone measured them. Comparisons
with A2A and A2A-Th, trained alone or as part of H-A2A v5: difference, its 95% interval, and a test on the per-seed success rates, an exact
permutation test for separate trainings and an exact sign-flip test for policies that come from the same checkpoints. With five seeds the
smallest possible two-sided p is 2/252 = 0.008 (permutation) and 2/32 = 0.063 (sign flip).

With one training per method (run_task.py --plan lost_commands) there are no seeds to compare. --by_start then compares H-A2A with the other
policies start by start, with an exact McNemar test. That says how sure the difference is for these trainings, not for new ones.

    python scripts/h_a2a/analyze_tasks.py --store <folder> --split dev --by_start

The table of the trainings behind the numbers comes from the card.json that run_task.py writes for each. It says so if the trainings of
one row differ in anything but their seed, or if the two data versions of a task do not hold the same demonstrations.

The intervals are bootstraps over seeds and over start states. Every run starts from the same states, so one draw of states is used
for all seeds and both methods of a comparison; policies from the same checkpoints also share the draw of seeds.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from aggregate_eval import permutation_test
from recipe import BEFORE

KEY = "success_release_aware"
COMMANDS = "h_a2a_v5_commands"


def lost(data: str) -> bool:
    """Whether a data version holds finger positions in the place of the gripper commands."""
    return "_lost" in data or "_recorded" in data


def ours(data: str) -> str:
    """The training that is H-A2A on this data version."""
    return COMMANDS if lost(data) else "h_a2a_v5"


def with_commands(data: str) -> str:
    """The version of the same demonstrations that holds gripper commands."""
    return data.replace("_recorded_common_motionlabels", "_motion_common").replace("_recorded_common", "_motion_common").replace("_lost", "")


def load(stores, split):
    """{task: {method: {seed: rows}}}. The same run in two folders is an error, not a silent choice."""
    out = {}
    for store in stores:
        for f in sorted(pathlib.Path(store).glob(f"eval/*/*/seed*/{split}/episodes.jsonl")):
            task, method, seed = f.parts[-5], f.parts[-4], int(f.parts[-3].removeprefix("seed"))
            runs = out.setdefault(task, {}).setdefault(method, {})
            assert seed not in runs, f"{task} {method} seed {seed} exists twice"
            rows = {r["episode"]: r for r in map(json.loads, open(f))}
            runs[seed] = [rows[k] for k in sorted(rows)]
    return out


def trainings(stores) -> str:
    """Table of the trainings, and whether those that are averaged or compared belong together."""
    cards, wrong = {}, []
    for store in stores:
        for f in sorted(pathlib.Path(store).glob("runs/*/*/seed*/card.json")):
            cards.setdefault(f.parts[-4], {}).setdefault(f.parts[-3], {})[int(f.parts[-2].removeprefix("seed"))] = json.loads(f.read_text())
    if not cards:
        return ""
    out = ["# Trainings", "", "| Data | Demonstrations | Training | Seeds | Used again | Code | GPU |", "|---|---|---|---|---|---|---|"]
    for data, methods in cards.items():
        if len({c["data_sha256"] for m in methods.values() for c in m.values()}) > 1:
            wrong.append(f"{data}: not all trainings used the same data")
        for method, by_seed in methods.items():
            c = [by_seed[s] for s in sorted(by_seed)]
            if len({json.dumps(BEFORE | x["settings"] | {"train_config.training_params.seed": None}, sort_keys=True) for x in c}) > 1:
                wrong.append(f"{data} {method}: the trainings have different settings")
            texts = (", ".join(sorted({x[k] for x in c})) for k in ("code", "gpu"))
            out.append(f"| {data} | {c[0]['episodes']} | {method} | {' '.join(map(str, sorted(by_seed)))} | {sum(bool(x['used_again_from']) for x in c)} | {' | '.join(texts)} |")
        other = with_commands(data)
        if other != data and other in cards and len({str(next(iter(next(iter(cards[d].values())).values()))["demonstrations"]) for d in (data, other)}) > 1:
            wrong.append(f"{other} and {data}: not the same demonstrations")
    return "\n".join([*out, "", *([f"!! {w}" for w in wrong] or ["Within every row only the seed differs, and both data versions of a task hold the same demonstrations."]), "", ""])


def trained(method: str) -> str:
    """Name of the training that a policy comes from: a2a_th -> a2a, h_a2a_v5_flow_th -> h_a2a_v5."""
    return re.sub(r"(_full|_scene|_path|_flow)?(_th|_motion)?$", "", method)


def outcomes(by_seed) -> np.ndarray:
    """(seeds, episodes) of 0 / 1."""
    return np.array([[bool(r[KEY]) for r in by_seed[s]] for s in sorted(by_seed)], float)


def interval(by_seed, other=None, same_checkpoints=False, n=10000, seed=0):
    """95% bootstrap interval of the mean success, or of its difference to `other` on the same start states."""
    rng = np.random.default_rng(seed)

    def draw(k):  # n bootstrap samples of k things, as weights
        return rng.multinomial(k, np.full(k, 1 / k), size=n) / k

    x = outcomes(by_seed)
    seeds, states = draw(len(x)), draw(x.shape[1])
    means = ((seeds @ x) * states).sum(1)
    if other is not None:
        y = outcomes(other)
        means -= (((seeds if same_checkpoints else draw(len(y))) @ y) * states).sum(1)
    return np.percentile(means, [2.5, 97.5])


def sign_flip_test(a, b):
    """Exact paired test on the mean of b - a, two-sided."""
    d = np.asarray(b, float) - np.asarray(a, float)
    means = [np.mean(d * s) for s in itertools.product((1, -1), repeat=len(d))]
    return float(d.mean()), float(np.mean(np.abs(means) >= abs(d.mean()) - 1e-12))


def compare(runs, ref, method):
    """Difference method - ref, its interval, two-sided p and the test; None if there are too few seeds."""
    same = trained(method) == trained(ref)
    if min(len(runs[ref]), len(runs[method])) < 2 or (same and sorted(runs[ref]) != sorted(runs[method])):
        return None
    a, b = (outcomes(runs[m]).mean(1) for m in (ref, method))
    diff, p = sign_flip_test(a, b) if same else permutation_test(list(a), list(b))[::2]
    return diff, interval(runs[method], runs[ref], same), p, "sign flip" if same else "permutation"


def mcnemar(ours, theirs):
    """Starts that only ours solves, that only theirs solves, and the exact two-sided p."""
    won, lost = (sum(a > b for a, b in zip(*pair)) for pair in ((ours, theirs), (theirs, ours)))
    n = won + lost
    return won, lost, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(won, lost) + 1)) / 2**n)


def by_start(data, hand) -> str:
    """H-A2A next to the other policies, start by start: the whole task and, where it was measured, the hand alone."""
    out = []
    for title, results in (("The whole task", data), ("The hand alone (the arm follows a path that is known to work)", hand)):
        lines = []
        for task, runs in results.items():
            hand_only = lost(task) and ours(task) + "_full" not in runs  # as in the test of 2026-12-27
            names = {"A2A": "h_a2a_v5_flow", "A2A-Th": "h_a2a_v5_flow_th", "A2A-M": "h_a2a_v5_flow_motion", "H-A2A": "h_a2a_v5_full" if hand_only else ours(task) + "_full"}
            solved = {k: {(seed, r["episode"]): bool(r[KEY]) for seed, rows in runs.get(m, {}).items() for r in rows} for k, m in names.items()}
            if not solved["H-A2A"]:
                continue
            line = f"  {task:40s}" + "".join(f"{np.mean(list(x.values())):9.2f}" if x else f"{'':9s}" for x in solved.values())
            for rival in ("A2A", "A2A-Th"):
                same = sorted(solved["H-A2A"].keys() & solved[rival].keys())
                if same:
                    won, less, p = mcnemar(*([x[k] for k in same] for x in (solved["H-A2A"], solved[rival])))
                    line += f"{f'+{won} -{less}, p ' + ('< 0.001' if p < 0.001 else f'= {p:.3f}'):>24s}"
            lines.append(line + "   (H-A2A: only the hand learned the commands)" * hand_only)
        if lines:
            out += [title, f"  {'':40s}" + "".join(f"{n:>9s}" for n in ("A2A", "A2A-Th", "A2A-M", "H-A2A")) + f"{'H-A2A against A2A':>24s}{'against A2A-Th':>24s}", *lines, ""]
    return "\n".join([*out, "+a -b: starts that only H-A2A solves, and that only the other one solves. p: exact McNemar test."])


def spread(by_seed) -> str:
    """Mean and standard deviation of the success over the trainings, in percent, and how many there are."""
    rate = [100 * x for x in outcomes(by_seed).mean(1)] if by_seed else []
    return f"{np.mean(rate):.1f}" + (f" ± {np.std(rate, ddof=1):.1f}" if len(rate) > 1 else "") + f" ({len(rate)})" if rate else ""


def summary(data) -> str:
    """The tables of the report. Every policy under the name that the report gives it."""
    order = sorted(data, key=lambda d: (with_commands(d), lost(d)))
    against = ("A2A", "A2A-Th")
    out = ["# Success on the whole task in %, mean ± standard deviation over the trainings (number of trainings)", ""]
    out += ["| Task | Gripper commands | A2A | A2A-Th | H-A2A | " + " | ".join(f"H-A2A − {x}" for x in against) + " |", "|---|---|---|---|---|---|---|"]
    for d in order:
        runs = {"A2A": data[d].get("h_a2a_v5_flow"), "A2A-Th": data[d].get("h_a2a_v5_flow_th"), "H-A2A": data[d].get(ours(d) + "_full")}
        gain = []
        for x in against:
            names = {"A2A": "h_a2a_v5_flow", "A2A-Th": "h_a2a_v5_flow_th"}
            c = compare(data[d], names[x], ours(d) + "_full") if runs[x] and runs["H-A2A"] else None
            gain.append(f"{100 * c[0]:+.1f} [{100 * c[1][0]:+.0f}, {100 * c[1][1]:+.0f}], p = {c[2]:.3f}" if c else "")
        out.append(f"| {d} | {'lost' if lost(d) else 'right'} | " + " | ".join(spread(x) for x in runs.values()) + " | " + " | ".join(gain) + " |")
    parts_of = {"A2A": "h_a2a_v5_flow", "commands read from A2A's output": "h_a2a_v5_flow_motion", "only the hand learns them": "h_a2a_v5_full",
                "only A2A learns them": COMMANDS + "_flow", "both: H-A2A": COMMANDS + "_full", "hand without A2A's fingers": COMMANDS + "_scene", "hand sees only the arm path": COMMANDS + "_path"}
    rows = [d for d in order if lost(d) and any(m in data[d] for m in parts_of.values())]
    if rows:
        out += ["", "# Lost commands: what each part adds, in %", "", "| Task | " + " | ".join(parts_of) + " |", "|---" * (len(parts_of) + 1) + "|"]
        out += [f"| {d} | " + " | ".join(spread(data[d].get(m)) for m in parts_of.values()) + " |" for d in rows]
    return "\n".join([*out, "", ""])


def references(runs):
    """
    A2A, A2A-Th and A2A-M, from their own training or from a v5 checkpoint, and H-A2A without its gripper network (h_a2a_v5_commands_flow:
    A2A that learned the commands).
    """
    return [m for m in runs if m in ("a2a", "a2a_th", "a2a_motion") or m.endswith(("_flow", "_flow_th", "_flow_motion"))]


def success(by_seed) -> str:
    return f"{outcomes(by_seed).mean():.3f}" if by_seed else ""


def parts(data, hand, arm) -> str:
    """Success of the whole policy next to that of its hand alone and its arm alone, which all policies of one checkpoint share."""
    out = ["## Hand and arm by themselves", "", "| task | method | whole policy | hand alone | arm alone |", "| --- | --- | --- | --- | --- |"]
    for task, runs in data.items():
        for m in runs:
            h, a = hand.get(task, {}).get(m), next((v for k, v in arm.get(task, {}).items() if trained(k) == trained(m)), None)
            if h or a:
                out.append(f"| {task} | {m} | {success(runs[m])} | {success(h)} | {success(a)} |")
    return "\n".join([*out, ""])


def report(data) -> str:
    out = []
    for task, runs in data.items():
        out += [f"## {task}", "", "| method | success | 95% interval | per seed | failures | switches / episode | policy ms |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for m, by_seed in runs.items():
            rate = [np.mean([bool(r[KEY]) for r in by_seed[s]]) for s in sorted(by_seed)]
            rows = [r for s in sorted(by_seed) for r in by_seed[s]]
            kinds = [r["failure"] for r in rows if r["failure"]]
            fails = ", ".join(f"{k} {kinds.count(k)}" for k in sorted(set(kinds), key=lambda k: -kinds.count(k))) or "none"
            lo, hi = interval(by_seed)
            std = f" ± {np.std(rate, ddof=1):.3f}" if len(rate) > 1 else ""
            out.append(
                f"| {m} | {np.mean(rate):.3f}{std} | {lo:.2f} to {hi:.2f} | {', '.join(f'{x:.2f}' for x in rate)} | {fails} of {len(rows)} "
                f"| {np.mean([r['n_gripper_switches'] for r in rows]):.2f} | {np.mean([r['policy_ms_replan_mean'] for r in rows]):.1f} |"
            )
        lines, refs = [], references(runs)
        for i, ref in enumerate(refs):
            for m in runs:
                c = compare(runs, ref, m) if m not in refs[: i + 1] else None
                if c:
                    lines.append(f"| {m} − {ref} | {c[0]:+.3f} | {c[1][0]:+.2f} to {c[1][1]:+.2f} | {c[2]:.3f} | {c[3]} |")
        if lines:
            out += ["", "| comparison | difference | 95% interval | two-sided p | test |", "| --- | --- | --- | --- | --- |", *lines]
        out.append("")
    lines = []
    for name in data:
        fixed = with_commands(name)
        if fixed != name and fixed in data:
            for m in data[name]:
                same = m if m in data[fixed] else m.replace(COMMANDS, "h_a2a_v5")  # a file with commands needs no training that recovers them
                c = compare({"before": data[name][m], "after": data[fixed].get(same, {})}, "before", "after")
                if c:
                    lines.append(f"| {fixed.removesuffix('_motion_common')} | {m} | {c[0]:+.3f} | {c[1][0]:+.2f} to {c[1][1]:+.2f} | {c[2]:.3f} | {c[3]} |")
    if lines:
        out += ["## With minus without the gripper commands, same demonstrations", "", "| task | method | difference | 95% interval | two-sided p | test |", "| --- | --- | --- | --- | --- | --- |", *lines, ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--out", type=pathlib.Path, help="folder for results.md")
    ap.add_argument("--by_start", action="store_true", help="compare the policies of each checkpoint start by start, for one training per method")
    args = ap.parse_args()
    data, hand, arm = (load(args.store, args.split + part) for part in ("", "_hand", "_arm"))
    if args.by_start:
        print(by_start(data, hand))
        return
    text = summary(data) + trainings(args.store) + "# Details\n\n" + report(data)
    if hand or arm:
        text += "\n" + parts(data, hand, arm) + "\n# The hand alone\n\n" + report(hand)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.md").write_text(text)


if __name__ == "__main__":
    main()
