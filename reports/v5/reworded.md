# Reworded questions (dev2, T1-T3)

501 questions; 495 reworded by Qwen3-VL-4B (text only, greedy), the rest kept as written because the rewording failed the automatic check. Mean share of the original content words still present: 78.6%. hit@4, labelled intervals; intervals 95%, uncorrected.

| System | original | reworded | reworded - original |
|---|---|---|---|
| S2m | 73.1 | 70.5 | -2.6 (-5.6, +0.2) |
| R7 | 80.6 | 79.4 | -1.2 (-2.6, +0.0) |
| R7 without options | 71.3 | 70.9 | -0.4 (-2.4, +1.6) |

| R7 - S2m | all | T1 | T2 | T3 |
|---|---|---|---|---|
| original | +7.6 (+3.0, +12.2) | +8.3 (+2.9, +14.0) | +8.0 (-1.4, +17.1) | +4.1 (-6.3, +14.1) |
| reworded | +9.0 (+3.9, +14.2) | +9.7 (+3.4, +16.3) | +8.7 (+0.0, +16.8) | +6.8 (-2.9, +17.3) |
| original, R7 without options (S2m still sees them) | -1.8 (-6.6, +2.9) | | | |
| reworded, R7 without options (S2m still sees them) | +0.4 (-4.8, +5.6) | | | |

## Options hidden from both systems (original questions)

| | all | T1 | T2 | T3 |
|---|---|---|---|---|
| S2m without options | 60.9 | 66.6 | 39.1 | 79.5 |
| R7 without options | 71.3 | 76.2 | 53.6 | 84.9 |
| R7 - S2m | +10.4 (+5.5, +15.4) | +9.7 (+3.4, +16.1) | +14.5 (+6.3, +22.6) | +5.5 (-6.6, +17.4) |
| S2m: hidden - shown | -12.2 (-16.1, -8.5) | | | |
| R7: hidden - shown | -9.4 (-12.6, -6.2) | | | |

Limit: the rewording changed at least one option in 4.4% of questions only; quoted slide labels stay.

Only the 495 questions that were reworded: R7 - S2m +7.5 (+2.8, +12.1) as written, +8.9 (+3.8, +14.1) reworded.

## Time per question, same machine (seconds; GPU encoders; dev2, original questions)

| System | choose | decode | total mean | total median |
|---|---|---|---|---|
| S2m | 0.485 | 0.485 | 0.970 | 0.754 |
| R7 | 0.017 | 0.066 | 0.084 | 0.073 |

150 questions T1-T3, every step of both systems from the question to the four decoded frames (S2m: pool, query embedding, selection; R7: scoring, decoding). Both warmed up on 5 questions, videos read into the file cache first, nothing else on the GPU. R7's index load per lecture (from disk): mean 0.028 s. Not included, once per video: R7's frame text (2.1-3.7 s per video minute on the CPU, three lectures), and the picture features both systems use.
