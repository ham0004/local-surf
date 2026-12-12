# Full review of the dev2 questions (rules: docs/v5/dev2_review.md)

Answers per reviewer: fable 530, gpt62 266, gemini_neon 530 (of 530).

## Majority defects (at least two reviewers)

| defect | all | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|
| key doubtful or wrong | 0.9% of 530 | 0.7% of 290 | 1.4% of 138 | 0.0% of 73 | 3.4% of 29 |
| a second option defensible | 1.1% of 530 | 0.7% of 290 | 1.4% of 138 | 2.7% of 73 | 0.0% of 29 |
| not tied to one slide | 4.7% of 530 | 0.7% of 290 | 15.9% of 138 | 1.4% of 73 | 0.0% of 29 |
| giveaway | 16.0% of 530 | 15.9% of 290 | 6.5% of 138 | 26.0% of 73 | 37.9% of 29 |
| answerable from general knowledge | 10.9% of 530 | 14.1% of 290 | 2.2% of 138 | 12.3% of 73 | 17.2% of 29 |
| answer said aloud (T1/T2) | 36.0% of 428 | 48.3% of 290 | 10.1% of 138 | 0.0% of 0 | 0.0% of 0 |
| T4 does not need both slides | 75.9% of 29 | 0.0% of 0 | 0.0% of 0 | 0.0% of 0 | 75.9% of 29 |

Flagged (any majority defect): 286 of 530. Undecided fields (fewer than two votes): none.

## Agreement between reviewers (percent, per field)

| field | fable-gpt62 | fable-gemini_neon | gpt62-gemini_neon |
|---|---|---|---|
| key | 98 (266) | 99 (530) | 98 (266) |
| second_right | 98 (266) | 98 (530) | 98 (266) |
| slide_tied | 100 (266) | 99 (530) | 100 (266) |
| giveaway | 88 (266) | 90 (530) | 93 (266) |
| general_knowledge | 88 (266) | 94 (530) | 91 (266) |
| said_aloud | 97 (214) | 96 (428) | 95 (214) |
| t4_needs_both | 100 (17) | 97 (29) | 100 (17) |

## Rerun on dev2 T1-T3 (descriptive; dev2 has been inspected)

### Finding the slide (hit@4)

| group | questions | lectures | S2m | R7 | R7 - S2m (95% interval) |
|---|---|---|---|---|---|
| all T1-T3 | 501 | 98 | 73.1 | 80.6 | +7.6 (+3.0, +12.2) |
| not flagged (rule) | 239 | 93 | 68.2 | 80.8 | +12.6 (+5.3, +19.8) |
| no label defect (key, second option, slide tie) | 468 | 98 | 75.6 | 83.3 | +7.7 (+2.9, +12.6) |
| not flagged T1 | 103 | 65 | 68.0 | 88.3 | +20.4 (+9.3, +31.6) |
| not flagged T2 | 90 | 54 | 56.7 | 66.7 | +10.0 (+0.0, +20.6) |
| not flagged T3 | 46 | 37 | 91.3 | 91.3 | +0.0 (-12.5, +11.9) |

### Answer accuracy, R7 - S2m (refusal counts as wrong)

| reader | all T1-T3 | not flagged |
|---|---|---|
| Qwen3-VL-4B | 85.4 vs 84.0: +1.4 (-1.6, +4.4) | 79.5 vs 74.1: +5.4 (-0.4, +11.2) |
| Qwen3-VL-2B | 79.6 vs 78.4: +1.2 (-2.2, +4.6) | 69.0 vs 65.7: +3.3 (-2.8, +9.5) |
| Ministral-3-3B | 76.6 vs 72.3: +4.4 (+0.0, +8.6) | 66.1 vs 59.0: +7.1 (+0.4, +13.7) |
