"""
Tables for the report from the results folder that run_task.py fills (one folder or several, e.g. one per team member):

    python scripts/h_a2a/analyze_tasks.py --store <folder> [<folder> ...] --out docs/h_a2a/three_tasks

Per task and method: success per seed, mean and standard deviation over seeds, a 95% interval, failure types, gripper switches
and policy time. The interval resamples seeds and, inside a seed, episodes. Comparisons with A2A and A2A-Th on the per-seed success rates:
exact permutation test for separately trained methods, exact sign-flip test for A2A against A2A-Th (the same checkpoints).
With five seeds the smallest possible two-sided p is 2/252 = 0.008 (permutation) and 2/32 = 0.063 (sign flip).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from aggregate_eval import permutation_test

KEY = "success_release_aware"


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


def interval(by_seed, n=10000, seed=0):
    """95% bootstrap interval of the mean success: seeds, then episodes of each drawn seed."""
    ok = [np.array([bool(r[KEY]) for r in rows], float) for rows in by_seed.values()]
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(ok), size=(n, len(ok)))
    # resampled mean of N Bernoulli outcomes with the seed's rate
    means = np.stack([rng.binomial(len(x), x.mean(), size=(n, len(ok))) / len(x) for x in ok])
    return np.percentile(means[pick, np.arange(n)[:, None], np.arange(len(ok))].mean(1), [2.5, 97.5])


def sign_flip_test(a, b):
    """Exact paired test on the mean of b - a, two-sided."""
    d = np.asarray(b, float) - np.asarray(a, float)
    means = [np.mean(d * s) for s in itertools.product((1, -1), repeat=len(d))]
    return float(d.mean()), float(np.mean(np.abs(means) >= abs(d.mean()) - 1e-12))


def compare(runs, ref, method):
    a, b = ([np.mean([bool(r[KEY]) for r in runs[m][s]]) for s in sorted(runs[m])] for m in (ref, method))
    if min(len(a), len(b)) < 2:
        return None
    if method.removesuffix("_th") == ref.removesuffix("_th"):
        return None if sorted(runs[ref]) != sorted(runs[method]) else (*sign_flip_test(a, b), "sign flip")
    diff, _, p = permutation_test(a, b)
    return diff, p, "permutation"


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
        lines = []
        for ref in ("a2a", "a2a_th"):
            for m in runs:
                if ref in runs and m != ref and not (ref == "a2a_th" and m == "a2a"):
                    c = compare(runs, ref, m)
                    if c:
                        lines.append(f"| {m} − {ref} | {c[0]:+.3f} | {c[1]:.3f} | {c[2]} |")
        if lines:
            out += ["", "| comparison | difference | two-sided p | test |", "| --- | --- | --- | --- |", *lines]
        out.append("")
    lines = []
    for name in data:
        fixed = name.replace("_recorded_common", "_motion_common")
        if name.endswith("_recorded_common") and fixed in data:
            for m in data[name]:
                c = compare({"before": data[name][m], "after": data[fixed].get(m, {})}, "before", "after")
                if c:
                    lines.append(f"| {fixed.removesuffix('_motion_common')} | {m} | {c[0]:+.3f} | {c[1]:.3f} | {c[2]} |")
    if lines:
        out += ["## Recovered minus recorded gripper commands, same demonstrations", "", "| task | method | difference | two-sided p | test |", "| --- | --- | --- | --- | --- |", *lines, ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--out", type=pathlib.Path, help="folder for results.md")
    args = ap.parse_args()
    text = report(load(args.store, args.split))
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.md").write_text(text)


if __name__ == "__main__":
    main()
