# Learned fusion weights (gradient descent), train2

490 questions, 5-fold CV by lecture, inner CV for the regularisation. Rule: docs/v5/research_log.md step 20.

| fold | regularisation | weights (BM25, speech, picture, dense) |
|---|---|---|
| 0 | 0.1 | [0.59, 0.7, 1.17, 0.35] |
| 1 | 0.1 | [0.55, 0.68, 1.1, 0.4] |
| 2 | 0.1 | [0.58, 0.64, 1.11, 0.34] |
| 3 | 0.1 | [0.58, 0.67, 1.07, 0.37] |
| 4 | 0.1 | [0.57, 0.63, 1.1, 0.41] |

Cross-validated hit@4 82.9 against R7 80.6: +2.2 (+0.4, +4.2); T2 +3.6 (-0.8, +8.3).
**Decision: one dev2 run.**
