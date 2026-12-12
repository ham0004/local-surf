# Answer accuracy on dev2 (W20; development data)

Each condition shows four frames chosen by a system (no transcript); q_only shows nothing but the question and options; t_only shows 600 transcript words ranked by BM25. Accuracy in percent; main columns on types T1-T3. Paired differences: lectures resampled, 10,000 draws, uncorrected.

## qwen3vl4b

| Condition | T1-T3 | T1 | T2 | T3 | not guessable | T4 |
|---|---|---|---|---|---|---|
| S2m | 84.0 | 89.0 | 73.2 | 84.9 | 74.7 | 72.4 |
| R5 | 79.2 | 82.8 | 68.1 | 86.3 | 66.5 | 75.9 |
| S7-lite | 85.4 | 90.3 | 73.9 | 87.7 | 76.3 | 79.3 |
| R7 | 85.4 | 90.3 | 73.2 | 89.0 | 76.8 | 79.3 |
| q_only | 49.5 | 53.1 | 45.7 | 42.5 | 18.0 | 69.0 |
| t_only | 57.3 | 65.5 | 43.5 | 50.7 | 32.5 | 72.4 |

| Contrast | T1-T3 | not guessable |
|---|---|---|
| R7 - S2m | +1.4 (-1.6, +4.4) | +2.1 (-4.7, +8.9) |
| S7-lite - R7 | +0.0 (-1.6, +1.6) | -0.5 (-3.6, +2.5) |
| S7-lite - S2m | +1.4 (-1.6, +4.3) | +1.5 (-5.7, +8.6) |
| R7 - q_only | +35.9 (+30.9, +40.8) | +58.8 (+50.5, +66.5) |
| R7 - t_only | +28.1 (+23.1, +33.2) | +44.3 (+36.5, +52.2) |

## qwen3vl2b

| Condition | T1-T3 | T1 | T2 | T3 | not guessable | T4 |
|---|---|---|---|---|---|---|
| S2m | 78.4 | 86.2 | 59.4 | 83.6 | 66.0 | 69.0 |
| R5 | 76.2 | 82.4 | 59.4 | 83.6 | 62.4 | 62.1 |
| S7-lite | 79.2 | 86.2 | 63.8 | 80.8 | 66.0 | 69.0 |
| R7 | 79.6 | 86.6 | 63.8 | 82.2 | 65.5 | 79.3 |
| q_only | 43.1 | 45.5 | 34.8 | 49.3 | 23.7 | 69.0 |
| t_only | 50.7 | 57.2 | 39.1 | 46.6 | 31.4 | 69.0 |

| Contrast | T1-T3 | not guessable |
|---|---|---|
| R7 - S2m | +1.2 (-2.2, +4.6) | -0.5 (-7.4, +6.4) |
| S7-lite - R7 | -0.4 (-2.0, +1.2) | +0.5 (-2.5, +3.5) |
| S7-lite - S2m | +0.8 (-2.8, +4.3) | +0.0 (-7.1, +7.1) |
| R7 - q_only | +36.5 (+31.6, +41.4) | +41.8 (+33.0, +50.8) |
| R7 - t_only | +28.9 (+24.2, +33.7) | +34.0 (+24.9, +43.1) |

## Rule (W20)

R7 - S2m accuracy must have a lower interval bound above -1.0 point.

```
{
 "qwen3vl4b": {
  "diff": {
   "diff": 1.4,
   "lo": -1.6,
   "hi": 4.4,
   "p": 0.40075992400759924,
   "n": 501,
   "lectures": 98
  },
  "pass": false
 },
 "qwen3vl2b": {
  "diff": {
   "diff": 1.2,
   "lo": -2.2,
   "hi": 4.6,
   "p": 0.5373462653734626,
   "n": 501,
   "lectures": 98
  },
  "pass": false
 }
}
```
