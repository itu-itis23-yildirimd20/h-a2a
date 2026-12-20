# Results: eval_outputs/tier1/bowl

| method | states | seeds | episodes/seed | release-aware success | checker once (released) | stable | failures (all seeds) | switches/ep | re-grasp eps | policy ms (replan) | sim ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a2a | heldout | 0,1,2,3,4 | 100 | 0.728 ± 0.225 | 0.736 ± 0.223 | 0.718 ± 0.224 | grasp_miss 73, transport 59, release 4 | 3.43 | 154 | 63.7 | 100.4 |
| a2a | seen | 0,1,2,3,4 | 50 | 0.824 ± 0.146 | 0.836 ± 0.129 | 0.816 ± 0.150 | grasp_miss 21, transport 20, release 3 | 2.95 | 55 | 69.0 | 96.5 |
| a2a_th | heldout | 0,1,2,3,4 | 100 | 0.976 ± 0.029 | 0.982 ± 0.025 | 0.972 ± 0.031 | transport 7, release 3, grasp_miss 2 | 2.42 | 98 | 65.2 | 101.5 |
| h_a2a | heldout | 0,1,2,3,4 | 100 | 0.244 ± 0.129 | 0.550 ± 0.160 | 0.204 ± 0.105 | release 153, no_close 136, grasp_miss 70, transport 19 | 1.25 | 57 | 70.0 | 102.5 |
| h_a2a | seen | 0,1,2,3,4 | 50 | 0.244 ± 0.249 | 0.552 ± 0.202 | 0.224 ± 0.217 | release 77, grasp_miss 52, no_close 51, transport 9 | 1.29 | 17 | 77.5 | 98.0 |

## Primary test: H-A2A vs A2A, release-aware success, 100 held-out states, 5 seeds each
A2A per seed: [0.48, 0.83, 0.49, 0.93, 0.91]  H-A2A per seed: [0.26, 0.13, 0.14, 0.45, 0.24]
difference (H-A2A - A2A) = -0.484; exact permutation test over 252 splits: one-sided p = 1.0000, two-sided p = 0.0079
