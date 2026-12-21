# Results: eval_outputs/tier2/bowl

| method | states | seeds | episodes/seed | release-aware success | checker once (released) | stable | failures (all seeds) | switches/ep | re-grasp eps | policy ms (replan) | sim ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a2a_bce | heldout | 0,1 | 100 | 0.780 ± 0.141 | 0.835 ± 0.078 | 0.735 ± 0.191 | transport 20, grasp_miss 13, release 11 | 4.12 | 124 | 67.0 | 97.0 |
| a2a_os | heldout | 0,1 | 100 | 0.645 ± 0.346 | 0.650 ± 0.354 | 0.630 ± 0.354 | grasp_miss 45, transport 25, release 1 | 4.12 | 81 | 61.4 | 95.9 |
| a2a_os_th | heldout | 0,1 | 100 | 0.985 ± 0.007 | 0.995 ± 0.007 | 0.975 ± 0.021 | release 2, grasp_miss 1 | 2.72 | 54 | 73.4 | 84.9 |
| h_a2a_fullhist | heldout | 0,1 | 100 | 0.335 ± 0.233 | 0.790 ± 0.085 | 0.325 ± 0.233 | release 91, transport 21, grasp_miss 13, no_close 8 | 1.63 | 28 | 63.3 | 97.4 |
| h_a2a_lambda05 | heldout | 0 | 100 | 0.540 ± 0.000 | 0.800 ± 0.000 | 0.360 ± 0.000 | release 26, no_close 10, grasp_miss 8, transport 2 | 1.88 | 25 | 68.9 | 101.9 |
| h_a2a_lambda20 | heldout | 0 | 100 | 0.120 ± 0.000 | 0.440 ± 0.000 | 0.100 ± 0.000 | no_close 39, release 32, grasp_miss 13, transport 4 | 0.83 | 3 | 70.8 | 96.8 |
| h_a2a_rho1 | heldout | 0,1 | 100 | 0.540 ± 0.028 | 0.710 ± 0.057 | 0.490 ± 0.028 | release 34, grasp_miss 32, no_close 19, transport 7 | 1.81 | 31 | 67.0 | 97.9 |
| h_a2a_rho8 | heldout | 0 | 100 | 0.110 ± 0.000 | 0.390 ± 0.000 | 0.100 ± 0.000 | no_close 44, release 28, grasp_miss 12, transport 5 | 0.70 | 2 | 68.8 | 98.2 |

Primary test not computed yet: needs 5 seeds x 100 held-out episodes for a2a and h_a2a (have a2a [], h_a2a []).
