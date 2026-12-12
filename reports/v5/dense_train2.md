# Fourth score (meaning-based slide text): train2 cross-validation

490 questions T1-T3, 99 lectures. Rule (docs/v5/research_log.md step 18): advance one setting to dev2 only if the cross-validated gain over R7 is at least +1.5 with a lower bound above 0 and figure questions (T2) lose no more than 1 point.

| setting (BM25-speech-picture-dense) | hit@4 | T2 | minus R7 |
|---|---|---|---|
| R7 1-1-1-0 | 80.6 | 64.3 | - |
| 1-1-1-0.25 | 81.0 | 65.7 | +0.4 (-0.8, +1.7) |
| 1-1-1-0.5 | 80.6 | 66.4 | +0.0 (-1.8, +1.8) |
| 1-1-1-1 | 81.6 | 66.4 | +1.0 (-0.8, +3.0) |
| 0.75-1-1-0.25 | 81.8 | 66.4 | +1.2 (+0.0, +2.7) |
| 0.5-1-1-0.5 | 82.4 | 67.1 | +1.8 (+0.2, +3.5) |
| 0-1-1-1 | 82.0 | 67.9 | +1.4 (-1.3, +4.1) |
| 1-0.5-1-0.5 | 82.0 | 67.9 | +1.4 (-0.6, +3.5) |
| 1-1-2-0.5 | 82.7 | 67.9 | +2.0 (+0.2, +4.0) |
| 1-1-2-0 | 81.6 | 65.7 | +1.0 (-0.8, +2.9) |
| 1-0.5-1-0 | 80.4 | 65.0 | -0.2 (-1.8, +1.4) |
| max(BM25,dense)-1-1 | 81.0 | 62.9 | +0.4 (-1.7, +2.4) |

Chosen per fold: 1-0.5-1-0.5, 1-1-2-0.5, 0.5-1-1-0.5, 1-1-2-0.5, 1-1-2-0.5. Cross-validated estimate: 81.8 against R7 80.6: +1.2 (-0.4, +3.0); T2 +2.1 (-2.1, +6.3). Best on all of train2: 1-1-2-0.5.
**Decision: stop; R7 stays; the grid is a robustness table.**
