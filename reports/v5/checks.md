# Checks without model calls

Development data (old dev, train2, dev2). hit@4: one of the four frames lies in a labelled interval (1 s tolerance). Intervals: 95%, lectures resampled, uncorrected.

## V2. Frame coverage (gate H1 asks for 97% on old dev)

| cohort | questions | representative frame | middle frame | either |
|---|---|---|---|---|
| dev | 514 | 92.8 | 89.5 | 96.1 |
| train2 | 490 | 93.3 | 93.3 | 96.5 |
| dev2 | 501 | 94.0 | 93.2 | 96.8 |

R7 showing each chosen state's middle frame instead of its representative frame (dev2): 79.6 against 80.6; difference -1.0 (-3.0, +1.0).

## A. Ablation of R7 (dev2, 501 questions T1-T3, hit@4)

| Variant | all | T1 | T2 | T3 | minus R7 | minus S2m |
|---|---|---|---|---|---|---|
| R7 (all three scores, one frame per slide) | 80.6 | 87.2 | 61.6 | 90.4 | - | +7.6 (+3.0, +12.2) |
| without slide text | 75.0 | 80.0 | 57.2 | 89.0 | -5.6 (-9.2, -2.0) | +2.0 (-2.2, +6.1) |
| without speech | 78.4 | 83.8 | 61.6 | 89.0 | -2.2 (-4.3, -0.2) | +5.4 (+0.6, +10.0) |
| without picture | 73.9 | 81.4 | 50.7 | 87.7 | -6.8 (-9.2, -4.5) | +0.8 (-4.3, +5.7) |
| slide text only | 68.3 | 75.5 | 47.1 | 79.5 | -12.4 (-15.6, -9.3) | -4.8 (-10.0, +0.4) |
| speech only | 60.1 | 64.5 | 40.6 | 79.5 | -20.6 (-25.3, -15.9) | -13.0 (-17.7, -8.3) |
| picture only | 71.1 | 77.9 | 55.1 | 74.0 | -9.6 (-13.8, -5.3) | -2.0 (-6.1, +2.0) |
| all three, repeats of a slide allowed | 80.8 | 87.2 | 62.3 | 90.4 | +0.2 (+0.0, +0.6) | +7.8 (+3.2, +12.3) |
| without slide text, repeats allowed | 75.0 | 79.7 | 58.0 | 89.0 | -5.6 (-9.3, -2.0) | +2.0 (-2.1, +6.1) |
| S2m | 73.1 | | | | | - |

## M. Where R7 loses (dev2)

| reason | T1 | T2 | T3 | all |
|---|---|---|---|---|
| no state's shown frame lies in the interval | 1 | 5 | 0 | 6 |
| no state's shown frame lies in the interval; a state labelled as the right slide was shown | 15 | 6 | 3 | 24 |
| ranked 5-8 | 10 | 16 | 3 | 29 |
| ranked 9 or lower | 9 | 24 | 1 | 34 |
| right slide shown, at a time outside the labelled interval | 2 | 2 | 0 | 4 |
| total | 37 | 53 | 7 | 97 |
