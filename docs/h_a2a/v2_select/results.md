# Results: eval_outputs/v2_select

| method | states | seeds | episodes/seed | release-aware success | checker once (released) | stable | failures (all seeds) | switches/ep | re-grasp eps | policy ms (replan) | sim ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a2a | val | 0 | 50 | 0.520 ± 0.000 | 0.520 ± 0.000 | 0.500 ± 0.000 | grasp_miss 13, transport 11 | 4.02 | 24 | 63.8 | 98.0 |
| a2a_th | val | 0 | 50 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.980 ± 0.000 | - | 2.56 | 11 | 72.9 | 89.9 |
| h_a2a | val | 0 | 50 | 0.280 ± 0.000 | 0.640 ± 0.000 | 0.200 ± 0.000 | release 18, no_close 10, grasp_miss 6, transport 2 | 1.34 | 7 | 72.3 | 98.2 |
| h_a2a_rho1 | val | 0 | 50 | 0.560 ± 0.000 | 0.780 ± 0.000 | 0.480 ± 0.000 | release 11, grasp_miss 5, no_close 4, transport 2 | 1.72 | 5 | 70.0 | 99.5 |
| h_a2a_v2a | val | 0 | 50 | 0.000 ± 0.000 | 0.860 ± 0.000 | 0.000 ± 0.000 | release 43, grasp_miss 6, no_close 1 | 1.12 | 1 | 70.0 | 102.8 |
| h_a2a_v2b | val | 0 | 50 | 0.700 ± 0.000 | 0.700 ± 0.000 | 0.680 ± 0.000 | no_close 7, grasp_miss 7, transport 1 | 2.28 | 13 | 66.9 | 97.0 |
| h_a2a_v2c | val | 0 | 50 | 0.000 ± 0.000 | 0.920 ± 0.000 | 0.000 ± 0.000 | release 46, grasp_miss 4 | 1.02 | 0 | 70.9 | 103.2 |

Primary test not computed yet: needs 5 seeds x 100 held-out episodes for a2a and h_a2a (have a2a [], h_a2a []).
