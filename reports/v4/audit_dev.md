# Audits D1-D4 on dev (W11; development, descriptive)

## D1. S2m's candidate misses: share recovered by each route's 10 best states

73 of 514 questions (14.2%) have no S2m candidate in a labelled interval.

| Route | recovered in top 10 states |
|---|---|
| ocr | 66 (90.4%) |
| speech | 49 (67.1%) |
| visual | 65 (89.0%) |
| R5 ranked times | 58 (79.5%) |

## D2. S2m's selection misses

45 questions (8.8%) have a candidate inside but no chosen frame inside.
In 27 of them (60.0%) the pool's best frame-text match is an inside candidate.

## D3. Different states among the four shown frames

| System | mean different states | share with 4 |
|---|---|---|
| S1 | 3.63 | 75.9% |
| S2m | 3.65 | 76.3% |
| R5 | 3.30 | 49.8% |

## D4. Route complementarity (each route's own four frames over all states)

| Route | hit@4 | only this route hits |
|---|---|---|
| ocr | 78.8 | 4.5 |
| speech | 66.9 | 1.9 |
| visual | 78.4 | 3.9 |
| fused (R7) | 89.7 | - |

Union of the three routes (12 frames, not a system): 92.4. Best single route: 78.8. Room for hedging: 13.6 points (rule of thumb fixed in the plan: under 3 points means little room).
