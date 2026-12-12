# v5 (slide states): closed under the closing rule (2026-11-30)

Gate H3 failed: no v5 system beats R7 by 1.5 points on dev2. Under DIRECTION section 6 the branch is closed, R7 stays the
system of record, and the contribution is the evaluation and the analysis. No parts are added to rescue the method.
Two of three reviewers answered the question on 2026-11-30 (Claude Fable 5.2, Gemini 4 Neon); both said close now.
GPT-6.2 did not answer (its account ran out of credits).

Terms: hit@4 = one of the four shown frames lies in a labelled interval where the answer slide is visible (1 s
tolerance). state_hit@4 = one of them lies in a state accepted as the right slide. CV = 5-fold cross-validation over the 99
train2 lectures (490 questions T1-T3). dev2 = 501 questions T1-T3, development data whose misses had been inspected.

| Part | Result | Decision |
|---|---|---|
| B0 | equals frozen R7, 0 of 530 selections differ | check passed |
| N1 OCR word repair | CV +1.6 (+0.4, +3.0); dev2 +1.2 (-0.2, +2.7), state_hit +1.2 (-0.2, +2.8) | not kept |
| N2 overlap-aware fusion | CV +0.8 (+0.0, +1.8), state_hit +1.0 (+0.0, +2.1) | dropped |
| M1a lagged speech window | CV -0.8 (-1.8, +0.0) against N1 | dropped |
| M1b content-weighted lines | CV -1.0 (-2.9, +0.8) against N1 (its window saw all of train2, which could only help it) | dropped |
| M2 final-build frame | CV +0.0 | dropped |
| M3 learned fusion | not run; same design and label problem as v4's S8 | not pursued |
| M4 speech-slide similarity | not run (review 2026-11-26) | not pursued |
| M5 pairs of states | not run; needs a label check and has 29 questions | not pursued |
| N3 figure-region score | not run; needs the label check (W21), and dev2 is no longer clean for it | not pursued |

Gates H0 (boundary F1 0.676 against 0.75) and H1 (92.8% frame coverage on old dev against 97%) also failed; the work went
on under a written exception (v4 log step 5, v5 log steps 8 and 10). **30 of R7's 97 dev2 misses have no state frame inside
the labelled interval**, so about 6 points of hit@4 cannot be reached by ranking these states.

Intervals: 95%, lectures resampled (10,000 draws), uncorrected. Tables: `reports/v5/`.

## What happens next
- W21 stays as a check of the automatic labels, when the consent question is settled. It no longer decides a method.
- Final test: frozen R7 against frozen S2m on the fresh cohort, once, under the reviewed protocol and with the owner's go.
