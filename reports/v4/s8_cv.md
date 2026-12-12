# S8 trained picker: cross-validation on training lectures (W19)

1637 training pools (S7-lite candidates) from the old train and train2 cohorts, T4 excluded; 5 folds by lecture. 'fused' is S6's training-free picker on the same held-out folds. Labels: candidate inside the source segment's span (weight 1) or a valid repeat's span (0.5).

| Setting | CV hit@4 (S8) | CV hit@4 (fused) |
|---|---|---|
| all_32_top | 89.6 | 88.3 |
| all_32_greedy_any_rho0.5 | 89.5 | 88.3 |
| no_cues_32_top | 90.0 | 88.3 |
| no_cues_32_greedy_any_rho0.5 | 89.9 | 88.3 |
| all_64_top | 90.0 | 88.3 |
| all_64_greedy_any_rho0.5 | 89.9 | 88.3 |
| no_cues_64_top | 90.4 | 88.3 |
| no_cues_64_greedy_any_rho0.5 | 90.3 | 88.3 |

Kept: `no_cues_64_top`; final model: 3 seeds on all pools, `runs/v4/picker/ckpt/s8.pt`.
