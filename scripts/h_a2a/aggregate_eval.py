"""
Results table for a tier's evaluations, and the primary test.

Reads <root>/<method>/seed<k>/<states>/episodes.jsonl (written by evaluate.py) and prints a markdown table:
per method and state set, mean +- std over seeds of release-aware success, the released checker metric,
failure types, gripper switches, and timings.

Primary test (proposal): H-A2A vs A2A release-aware success on the held-out states, exact permutation test
over the 10 models (5 seeds each): all C(10,5) = 252 ways to split the 10 per-seed success rates into two
groups of 5; p = share of splits whose mean difference is at least the observed one.

    python scripts/h_a2a/aggregate_eval.py --root eval_outputs/tier1/bowl
"""

import argparse
import itertools
import json
import pathlib

import numpy as np


def load(root: pathlib.Path):
    runs = {}
    for jl in sorted(root.glob("*/seed*/*/episodes.jsonl")):
        method, seed, states = jl.parts[-4], int(jl.parts[-3].removeprefix("seed")), jl.parts[-2]
        rows = [json.loads(line) for line in open(jl)]
        runs[(method, states, seed)] = rows
    return runs


def permutation_test(a, b):
    """Exact two-group permutation test on the difference of means (b - a). Returns (diff, p_one_sided, p_two_sided)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.r_[a, b]
    n, k = len(pooled), len(b)
    obs = b.mean() - a.mean()
    diffs = []
    for idx in itertools.combinations(range(n), k):
        mask = np.zeros(n, bool)
        mask[list(idx)] = True
        diffs.append(pooled[mask].mean() - pooled[~mask].mean())
    diffs = np.array(diffs)
    eps = 1e-12
    return obs, float(np.mean(diffs >= obs - eps)), float(np.mean(np.abs(diffs) >= abs(obs) - eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval_outputs/tier1/bowl")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    runs = load(root)
    if not runs:
        print(f"no episodes.jsonl under {root}")
        return

    groups = {}
    for (method, states, seed), rows in runs.items():
        groups.setdefault((method, states), {})[seed] = rows

    def per_seed(rows, key):
        return float(np.mean([bool(r[key]) for r in rows]))

    print(f"# Results: {root}\n")
    print("| method | states | seeds | episodes/seed | release-aware success | checker once (released) | stable | failures (all seeds) | switches/ep | re-grasp eps | policy ms (replan) | sim ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    table = {}
    for (method, states), by_seed in sorted(groups.items()):
        seeds = sorted(by_seed)
        ra = [per_seed(by_seed[s], "success_release_aware") for s in seeds]
        co = [per_seed(by_seed[s], "success_checker_once") for s in seeds]
        st = [per_seed(by_seed[s], "success_stable") for s in seeds]
        rows = [r for s in seeds for r in by_seed[s]]
        fails = {}
        for r in rows:
            if r["failure"]:
                fails[r["failure"]] = fails.get(r["failure"], 0) + 1
        sw = np.mean([r["n_gripper_switches"] for r in rows])
        rg = sum(r["n_close_cmd"] > 1 for r in rows)
        pms = np.mean([r["policy_ms_replan_mean"] for r in rows])
        sms = np.mean([r["sim_ms_mean"] for r in rows])
        n_ep = sorted({len(by_seed[s]) for s in seeds})
        f = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"  # noqa: E731
        fs = ", ".join(f"{k} {v}" for k, v in sorted(fails.items(), key=lambda kv: -kv[1])) or "-"
        print(f"| {method} | {states} | {','.join(map(str, seeds))} | {'/'.join(map(str, n_ep))} | {f(ra)} | {f(co)} | {f(st)} | {fs} | {sw:.2f} | {rg} | {pms:.1f} | {sms:.1f} |")
        table[f"{method}/{states}"] = {"seeds": seeds, "release_aware": ra, "checker_once": co, "stable": st, "failures": fails,
                                       "switches_per_ep": float(sw), "regrasp_episodes": int(rg)}

    print()
    a = groups.get(("a2a", "heldout"), {})
    h = groups.get(("h_a2a", "heldout"), {})
    if len(a) == 5 and len(h) == 5 and all(len(v) == 100 for v in [*a.values(), *h.values()]):
        ra_a = [per_seed(a[s], "success_release_aware") for s in sorted(a)]
        ra_h = [per_seed(h[s], "success_release_aware") for s in sorted(h)]
        d, p1, p2 = permutation_test(ra_a, ra_h)
        print("## Primary test: H-A2A vs A2A, release-aware success, 100 held-out states, 5 seeds each")
        print(f"A2A per seed: {[round(x, 2) for x in ra_a]}  H-A2A per seed: {[round(x, 2) for x in ra_h]}")
        print(f"difference (H-A2A - A2A) = {d:+.3f}; exact permutation test over 252 splits: one-sided p = {p1:.4f}, two-sided p = {p2:.4f}")
        table["primary_test"] = {"a2a": ra_a, "h_a2a": ra_h, "diff": d, "p_one_sided": p1, "p_two_sided": p2}
    else:
        print(f"Primary test not computed yet: needs 5 seeds x 100 held-out episodes for a2a and h_a2a "
              f"(have a2a {sorted(a)}, h_a2a {sorted(h)}).")
    if args.json:
        json.dump(table, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
