# Free analyses on dev2 (T1-T3, 501 questions)

Plan step 1 of the review meeting of 2026-11-26. Saved answer records only; no new model calls. hit = one of the four shown frames lies in a labelled interval (1 s tolerance). Not guessable = guess_hits <= 1. Cells: percent correct (number of questions).

## 1a. Accuracy given hit and given miss (qwen3vl4b)

| System | group | correct when hit | correct when missed | difference |
|---|---|---|---|---|
| S2m | all | 89.9 (366) | 68.1 (135) | +21.7 |
| S2m | T1 | 95.2 (229) | 65.6 (61) | +29.6 |
| S2m | T2 | 78.4 (74) | 67.2 (64) | +11.2 |
| S2m | T3 | 84.1 (63) | 90.0 (10) | -5.9 |
| S2m | not guessable | 84.4 (141) | 49.1 (53) | +35.3 |
| R5 | all | 89.8 (353) | 54.1 (148) | +35.7 |
| R5 | T1 | 92.9 (224) | 48.5 (66) | +44.4 |
| R5 | T2 | 76.8 (69) | 59.4 (69) | +17.4 |
| R5 | T3 | 93.3 (60) | 53.8 (13) | +39.5 |
| R5 | not guessable | 82.6 (132) | 32.3 (62) | +50.3 |
| R7 | all | 89.9 (404) | 67.0 (97) | +22.8 |
| R7 | T1 | 94.5 (253) | 62.2 (37) | +32.3 |
| R7 | T2 | 74.1 (85) | 71.7 (53) | +2.4 |
| R7 | T3 | 92.4 (66) | 57.1 (7) | +35.3 |
| R7 | not guessable | 83.0 (159) | 48.6 (35) | +34.4 |
| S7-lite | all | 89.7 (406) | 67.4 (95) | +22.3 |
| S7-lite | T1 | 94.1 (254) | 63.9 (36) | +30.2 |
| S7-lite | T2 | 74.4 (86) | 73.1 (52) | +1.3 |
| S7-lite | T3 | 92.4 (66) | 42.9 (7) | +49.6 |
| S7-lite | not guessable | 83.4 (157) | 45.9 (37) | +37.5 |

## 1b. Figure questions (T2): S2m -> R7 (qwen3vl4b)

| S2m shows the slide | R7 shows the slide | questions | S2m correct | R7 correct | net |
|---|---|---|---|---|---|
| no | no | 41 | 28 | 32 | +4 |
| no | yes | 23 | 15 | 19 | +4 |
| yes | no | 12 | 11 | 6 | -5 |
| yes | yes | 62 | 47 | 44 | -3 |

## 1a. Accuracy given hit and given miss (qwen3vl2b)

| System | group | correct when hit | correct when missed | difference |
|---|---|---|---|---|
| S2m | all | 84.2 (366) | 63.0 (135) | +21.2 |
| S2m | T1 | 91.7 (229) | 65.6 (61) | +26.1 |
| S2m | T2 | 58.1 (74) | 60.9 (64) | -2.8 |
| S2m | T3 | 87.3 (63) | 60.0 (10) | +27.3 |
| S2m | not guessable | 74.5 (141) | 43.4 (53) | +31.1 |
| R5 | all | 85.6 (353) | 54.1 (148) | +31.5 |
| R5 | T1 | 90.6 (224) | 54.5 (66) | +36.1 |
| R5 | T2 | 65.2 (69) | 53.6 (69) | +11.6 |
| R5 | T3 | 90.0 (60) | 53.8 (13) | +36.2 |
| R5 | not guessable | 78.8 (132) | 27.4 (62) | +51.4 |
| R7 | all | 83.2 (404) | 64.9 (97) | +18.2 |
| R7 | T1 | 89.3 (253) | 67.6 (37) | +21.8 |
| R7 | T2 | 62.4 (85) | 66.0 (53) | -3.7 |
| R7 | T3 | 86.4 (66) | 42.9 (7) | +43.5 |
| R7 | not guessable | 71.7 (159) | 37.1 (35) | +34.6 |
| S7-lite | all | 83.3 (406) | 62.1 (95) | +21.1 |
| S7-lite | T1 | 89.0 (254) | 66.7 (36) | +22.3 |
| S7-lite | T2 | 64.0 (86) | 63.5 (52) | +0.5 |
| S7-lite | T3 | 86.4 (66) | 28.6 (7) | +57.8 |
| S7-lite | not guessable | 72.0 (157) | 40.5 (37) | +31.4 |

## 1b. Figure questions (T2): S2m -> R7 (qwen3vl2b)

| S2m shows the slide | R7 shows the slide | questions | S2m correct | R7 correct | net |
|---|---|---|---|---|---|
| no | no | 41 | 28 | 29 | +1 |
| no | yes | 23 | 11 | 15 | +4 |
| yes | no | 12 | 9 | 6 | -3 |
| yes | yes | 62 | 34 | 38 | +4 |

## 1b'. Within-question effect of showing the labelled slide (pooled)

For every reader and every question where some of the four systems show the labelled slide and some do not: mean correct with the slide minus mean correct without it (one value per reader and question). Same question, so no question mix; the other frames differ too, so this is not a pure slide effect.

| type | reader-question pairs | mean change in correctness (points) | 95% interval (lectures) |
|---|---|---|---|
| all | 360 | +31.8 | +25.3, +38.4 |
| T1 | 202 | +37.0 | +29.1, +45.2 |
| T2 | 112 | +22.8 | +14.9, +30.6 |
| T3 | 46 | +30.8 | +10.1, +50.4 |

## 1d. hit@4 by word overlap with the source slide's text (4B records' frames)

Overlap = share of question+option content words found in the OCR words of the source states. Note: RapidOCR often glues neighbouring words ("makingwaves"), which lowers the measured overlap.

| overlap | questions | S2m hit@4 | R5 hit@4 | R7 hit@4 | S7-lite hit@4 | R7 - S2m |
|---|---|---|---|---|---|---|
| none (0) (T1 49, T2 77, T3 13) | 139 | 58.3 | 57.6 | 51.8 | 53.2 | -6.5 |
| low (0-0.25] (T1 114, T2 31, T3 31) | 176 | 79.5 | 78.4 | 90.3 | 90.3 | +10.8 |
| mid (0.25-0.5] (T1 86, T2 25, T3 21) | 132 | 76.5 | 72.0 | 91.7 | 90.9 | +15.2 |
| high (> 0.5) (T1 41, T2 5, T3 8) | 54 | 81.5 | 74.1 | 96.3 | 98.1 | +14.8 |
