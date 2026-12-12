# Baselines and old systems on dev (W10)

514 questions on 96 lectures. Development data; the old dev cohort was used to choose the frozen study's settings, so these are development numbers, not test results. hit@4 and S-src: automatic labelled intervals with the 1 s tolerance; state_hit@4: a shown frame in a source state or a state of the same slide identity (labels from our own slide states, `src/videoqa/v4/labels.py`). Distinct states: mean number of different states among the shown frames.

| System | hit@4 | S-src | state_hit@4 | distinct states |
|---|---|---|---|---|
| S1 | 70.2 | 64.6 | 74.3 | 3.66 |
| S2m | 77.0 | 71.6 | 80.0 | 3.67 |
| R4 | 75.1 | 70.4 | 75.7 | 2.91 |
| R5 | 76.1 | 71.6 | 79.2 | 3.32 |
| R6 | 82.5 | 78.4 | 86.6 | 4.0 |
| R7 | 89.7 | 85.8 | 94.4 | 4.0 |
| R8 | 87.4 | 83.7 | 93.0 | 4.0 |

## Paired differences (hit@4, points, 95% interval; lectures resampled; uncorrected, development)

| Contrast | hit@4 | S-src |
|---|---|---|
| R6 - S2m | +5.4 (+0.4, +10.2) | +6.8 (+1.4, +12.3) |
| R6 - R5 | +6.4 (+1.4, +11.3) | +6.8 (+1.7, +11.9) |
| R7 - S2m | +12.6 (+8.0, +17.3) | +14.2 (+9.4, +19.0) |
| R7 - R5 | +13.6 (+9.3, +18.0) | +14.2 (+9.9, +18.5) |
| R8 - S2m | +10.3 (+5.8, +14.9) | +12.1 (+7.3, +16.9) |
| R8 - R5 | +11.3 (+6.7, +15.8) | +12.1 (+7.3, +16.7) |

## R6 development settings (hit@4, S-src)

| Setting | hit@4 | S-src |
|---|---|---|
| 0.75_False_q | 82.5 | 78.4 |
| 0.75_True_q | 81.5 | 78.0 |
| 0.4_False_q | 82.3 | 78.2 |
| 0.4_True_q | 81.1 | 77.6 |
| 0.75_False_qo | 81.3 | 78.4 |
| 0.75_True_qo | 82.1 | 78.8 |
| 0.4_False_qo | 81.9 | 78.8 |
| 0.4_True_qo | 81.7 | 78.2 |
| 0.75_False_qo_each | 82.1 | 79.0 |
| 0.75_True_qo_each | 81.9 | 79.0 |
| 0.4_False_qo_each | 82.1 | 78.6 |
| 0.4_True_qo_each | 82.1 | 78.6 |

## R7 development settings (hit@4, S-src)

| Setting | hit@4 | S-src |
|---|---|---|
| zsum_1-1-1 | 89.7 | 85.8 |
| zsum_1-0.5-1 | 87.9 | 84.0 |
| zsum_0.5-1-1 | 88.5 | 84.2 |
| zsum_1-1-0.5 | 88.5 | 84.2 |
| zsum_1-0-1 | 87.0 | 83.1 |
| zsum_0-1-1 | 80.0 | 75.3 |
| zsum_1-1-0 | 84.8 | 80.5 |
| zsum_2-1-1 | 87.7 | 83.9 |
| zsum_1-1-2 | 89.7 | 85.6 |
| zsum_0.5-0.5-1 | 89.7 | 85.6 |
| zsum_1-2-1 | 87.7 | 83.5 |
| rrf_1-1-1 | 84.6 | 80.5 |

## R8 development settings (hit@4, S-src)

| Setting | hit@4 | S-src |
|---|---|---|
| ocr_q | 74.1 | 70.2 |
| ocr_qo | 86.2 | 82.7 |
| speech_q | 59.9 | 54.5 |
| speech_qo | 73.2 | 67.3 |
| both_q | 74.5 | 70.2 |
| both_qo | 87.4 | 83.7 |
