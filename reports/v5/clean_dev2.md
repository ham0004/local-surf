# dev2 after cleaning (rules: docs/v5/research_log.md step 15)

T1-T3: 501 questions. Removed: picture-in-picture or decoration 45, answer said aloud 111 (both 4). Clean: 349. Of the clean ones, guessable from text (2 or 3 of 3) 218. Development data; descriptive.

## Finding the slide (hit@4)

| group | questions | S2m | R7 | R7 - S2m | R7 - S2m, options hidden from both |
|---|---|---|---|---|---|
| all T1-T3 (before cleaning) | 501 | 73.1 | 80.6 | +7.6 (+3.0, +12.2) | +10.4 (+5.5, +15.4) |
| clean | 349 | 72.5 | 82.8 | +10.3 (+4.8, +15.9) | +12.3 (+6.6, +18.4) |
| clean T1 | 192 | 76.0 | 89.1 | +13.0 (+5.9, +20.2) | +13.0 (+5.6, +21.1) |
| clean T2 | 92 | 56.5 | 65.2 | +8.7 (-2.2, +18.9) | +15.2 (+5.7, +24.7) |
| clean T3 | 65 | 84.6 | 89.2 | +4.6 (-7.6, +15.7) | +6.2 (-7.5, +19.7) |
| clean CHI | 204 | 72.5 | 85.3 | +12.7 (+5.8, +19.7) | +14.7 (+7.2, +22.0) |
| clean other sources | 145 | 72.4 | 79.3 | +6.9 (-1.9, +15.9) | +9.0 (+0.0, +18.8) |
| clean, not guessable | 131 | 71.0 | 82.4 | +11.5 (+2.4, +21.1) | +16.8 (+8.3, +25.6) |

## Answer accuracy, R7 - S2m (refusal counts as wrong)

| reader | clean | clean, not guessable |
|---|---|---|
| Qwen3-VL-4B | 83.1 vs 79.7: +3.4 (-0.6, +7.6) | 72.5 vs 67.2: +5.3 (-3.8, +15.1) |
| Qwen3-VL-2B | 77.7 vs 74.2: +3.4 (-1.1, +8.0) | 62.6 vs 59.5: +3.1 (-6.5, +13.1) |
| Ministral-3-3B | 73.4 vs 66.5: +6.9 (+1.7, +12.0) | 63.4 vs 55.0: +8.4 (+0.0, +17.1) |
