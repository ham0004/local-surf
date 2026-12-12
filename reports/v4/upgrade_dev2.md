# All systems on dev2 (W18; development data, settings frozen on old dev)

Main measure on 501 questions of types T1-T3 (98 lectures); T4 (29 two-slide questions) reported separately as 'both slides shown'. hit@4 and S-src: automatic labelled intervals (1 s tolerance); state_hit@4: our slide states. Speaker separation from training lectures is unverified (M3AV has no speaker ids).

| System | hit@4 | S-src | state_hit@4 | hit@4 T1 (n=290) | hit@4 T2 (n=138) | hit@4 T3 (n=73) | hit@4 not guessable (n=194) | T4 both (n=29) |
|---|---|---|---|---|---|---|---|---|
| S1 tuned pipeline (old) | 66.1 | 64.7 | 67.1 | 69.0 | 50.0 | 84.9 | 66.5 | 34.5 |
| S2m trained locator (old best) | 73.1 | 71.7 | 74.9 | 79.0 | 53.6 | 86.3 | 72.7 | 37.9 |
| R4 option-aware dense | 65.9 | 65.5 | 66.9 | 73.1 | 47.1 | 72.6 | 66.5 | 27.6 |
| R5 VSI-inspired | 70.5 | 69.3 | 74.1 | 77.2 | 50.0 | 82.2 | 68.0 | 37.9 |
| R6 frame-text word match | 74.3 | 73.3 | 79.0 | 81.4 | 58.0 | 76.7 | 74.7 | 34.5 |
| R7 simple fusion over states | 80.6 | 79.4 | 86.2 | 87.2 | 61.6 | 90.4 | 82.0 | 51.7 |
| R8 dense text | 74.3 | 73.5 | 79.6 | 85.5 | 44.2 | 86.3 | 70.1 | 51.7 |
| S6 new picker on S2m pools | 77.4 | 75.8 | 82.0 | 83.1 | 57.2 | 93.2 | 75.3 | 41.4 |
| S7 wide pool (S2m + R5 + text) | 81.4 | 80.2 | 86.8 | 87.6 | 63.0 | 91.8 | 82.0 | 55.2 |
| S7-nh (S1 picture + R5 + text) | 81.0 | 79.8 | 86.4 | 87.2 | 63.0 | 90.4 | 80.9 | 55.2 |
| S7-lite (R5 + text) | 81.0 | 79.8 | 86.4 | 87.6 | 62.3 | 90.4 | 80.9 | 55.2 |
| S8 trained picker | 82.8 | 81.6 | 87.2 | 91.4 | 58.7 | 94.5 | 82.5 | 51.7 |

## Paired differences (hit@4 on T1-T3, points, 95% interval, lectures resampled, uncorrected)

| Contrast | all T1-T3 | T1 | T2 | T3 |
|---|---|---|---|---|
| R7 - S2m | +7.6 (+3.0, +12.2) | +8.3 (+2.9, +14.0) | +8.0 (-1.4, +17.1) | +4.1 (-6.3, +14.1) |
| R7 - R5 | +10.2 (+5.8, +14.4) | +10.0 (+4.6, +15.4) | +11.6 (+3.8, +19.3) | +8.2 (+0.0, +16.7) |
| S7-lite - S2m | +8.0 (+3.1, +12.7) | +8.6 (+3.1, +14.5) | +8.7 (-0.8, +18.6) | +4.1 (-6.7, +14.3) |
| S7-lite - R7 | +0.4 (-1.4, +2.2) | +0.3 (-1.4, +2.2) | +0.7 (-4.6, +6.6) | +0.0 (-4.1, +4.0) |
| S6 - S2m | +4.4 (+1.4, +7.4) | +4.1 (+0.7, +7.9) | +3.6 (-1.4, +8.8) | +6.8 (-2.9, +16.0) |
| R6 - R7 | -6.4 (-9.9, -2.9) | -5.9 (-9.9, -2.1) | -3.6 (-11.0, +4.0) | -13.7 (-24.3, -3.9) |
| R8 - R7 | -6.4 (-9.9, -3.0) | -1.7 (-5.4, +1.8) | -17.4 (-25.5, -9.0) | -4.1 (-11.6, +2.7) |
| S8 - S7-lite | +1.8 (-0.6, +4.3) | +3.8 (+0.7, +6.9) | -3.6 (-9.3, +2.0) | +4.1 (+0.0, +9.5) |
| S8 - R7 | +2.2 (-0.2, +4.8) | +4.1 (+0.9, +7.5) | -2.9 (-8.1, +2.3) | +4.1 (+0.0, +9.3) |

## Gates (DIRECTION section 6)

```
{
 "G1": {
  "best": "S7-lite",
  "minus_S2m": {
   "diff": 8.0,
   "lo": 3.1,
   "hi": 12.7,
   "p": 0.0027997200279972004,
   "n": 501,
   "lectures": 98
  },
  "pass": true
 },
 "G3": {
  "finalist": "S7-lite",
  "hit_minus_R7": {
   "diff": 0.4,
   "lo": -1.4,
   "hi": 2.2,
   "p": 0.7667233276672333,
   "n": 501,
   "lectures": 98
  },
  "state_minus_R7": {
   "diff": 0.2,
   "lo": -1.6,
   "hi": 2.0,
   "p": 0.9303069693030697,
   "n": 501,
   "lectures": 98
  },
  "pass": false
 }
}
```
