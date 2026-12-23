# Results: eval_outputs/v2_final

| method | states | seeds | episodes/seed | release-aware success | checker once (released) | stable | failures (all seeds) | switches/ep | re-grasp eps | policy ms (replan) | sim ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| h_a2a_v2b | heldout | 0,1,2,3,4 | 100 | 0.692 ± 0.063 | 0.762 ± 0.047 | 0.656 ± 0.057 | grasp_miss 72, release 35, transport 27, no_close 20 | 2.50 | 132 | 73.1 | 92.4 |

Primary test not computed yet: needs 5 seeds x 100 held-out episodes for a2a and h_a2a (have a2a [], h_a2a []).

## h_a2a_v2b vs Tier 1 (release-aware success, 100 test states, seeds 0-4; post hoc, descriptive)
h_a2a_v2b: [0.67, 0.72, 0.68, 0.61, 0.78] mean 0.692
vs h_a2a: [0.26, 0.13, 0.14, 0.45, 0.24] mean 0.244 | difference +0.448 | exact permutation p two-sided 0.0079
vs a2a: [0.48, 0.83, 0.49, 0.93, 0.91] mean 0.728 | difference -0.036 | exact permutation p two-sided 0.7302
vs a2a_th: [0.93, 0.98, 0.97, 1.0, 1.0] mean 0.976 | difference -0.284 | exact permutation p two-sided 0.0079
