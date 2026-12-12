# v4 upgrade branch: closed under the closing rule (2026-11-22)

Gate G3 failed. Under DIRECTION section 6, this branch has no method beyond the simple fusion. **R7 is frozen as
"the upgrade"**, and no settings are added to rescue S7-lite or S8.

## Terms

- **hit@4.** At least one of the four frames shown to the answer model falls inside a labelled interval where the
  slide with the answer is visible (1 s tolerance).
- **state_hit@4.** At least one of the four frames falls in a slide state (a stretch of video showing one slide)
  that carries the answer, or in another state showing the same slide.
- **S2m.** The finished study's best system: trained locator plus its frame selection.
- **R7.** Simple fusion over slide states, with no training. For every slide state it adds three standardised
  scores: question words found in the text read from the frame, question similarity to the speech during the state,
  and question similarity to the picture. It then shows the best state of four different slides.
- **S7-lite.** The upgrade's training-free system. Candidates come from R5's ranking plus the ten best frame-text
  states; the new fused picker chooses four of them.
- **S8.** S7-lite's candidates with a picker trained on training lectures.
- **dev2.** 99 lectures that chose nothing, with new question types:
  - T1: text fact.
  - T2: figure or table.
  - T3: linked to the speech.
  - T4: needs two slides.

  It is development data; the test and fresh cohorts were not opened.

## Gates

| Gate | Rule | Result (dev2) | Pass |
|---|---|---|---|
| G1 | kept upgrade beats S2m by 3 points hit@4 | S7-lite - S2m +8.0 (+3.1, +12.7) | yes |
| G2 | S8 beats S7-lite by 1.5 points with a positive lower bound | +2.1 (-0.5, +4.6), all 530 questions | no |
| G3 | finalist beats R7 by 1.5 points hit@4 or state_hit@4 | S7-lite - R7 +0.4 (-1.4, +2.2); state_hit +0.2 (-1.6, +2.0) | no |

Intervals: 95%, lectures resampled (10,000 draws), uncorrected.

## Evidence (hit@4)

| System | old dev (514 q) | dev2 T1-T3 (501 q) | dev2 T1 text (290) | dev2 T2 figure (138) | dev2 T3 speech (73) |
|---|---|---|---|---|---|
| S2m (finished study) | 77.0 | 73.1 | 79.0 | 53.6 | 86.3 |
| R7 simple fusion | 89.7 | 80.6 | 87.2 | 61.6 | 90.4 |
| S7-lite | 88.9 | 81.0 | 87.6 | 62.3 | 90.4 |
| S8 (not kept) | 91.2 | 82.8 | 91.4 | 58.7 | 94.5 |

Old dev chose every setting, so its numbers are development numbers. Full tables: `reports/v4/baselines_dev.md`,
`reports/v4/upgrade_dev2.md`, `reports/v4/s8_cv.md`.

## What the branch found

1. **What the old pipeline lacked.** It did not read the text on the slides, and it counted seconds instead of
   slides. Counting by slide state means one frame per slide state and four different slides. A fusion of these
   cues with no training (R7) beats the finished study's best system by 12.6 points on old dev
   (+8.0 to +17.3) and 7.6 points on dev2 (+3.0 to +12.2).
2. **The candidates are no longer the problem.** S7-lite's candidates contain the slide for 98.5% of dev2
   questions. The loss is at the pick: 18.5% of questions.
3. **Figure and table questions are the open problem.** Every system stays between 44 and 63 hit@4 on T2. Text
   alone (R8, dense text) falls to 44.2.
4. **The trained picker learned text facts.** S8 gains on text facts (T1 +4.1 over R7, +0.9 to +7.5) and loses on
   figure questions (T2 -2.9). Most of its training questions come from the old training cohort, where every
   question quotes slide text. This is a lead for the slide-state branch (v5), not a reason to change S8 here.

## Answer accuracy (W20)

Each condition shows the four frames a system chose (no transcript). Accuracy on dev2 types T1-T3 (501 questions):

| Condition | Qwen3-VL-4B | Qwen3-VL-2B |
|---|---|---|
| S2m | 84.0 | 78.4 |
| R7 | 85.4 | 79.6 |
| S7-lite | 85.4 | 79.2 |
| question and options only | 49.5 | 43.1 |
| 600 transcript words only | 57.3 | 50.7 |

R7 - S2m: +1.4 (-1.6, +4.4) with the 4B, +1.2 (-2.2, +4.6) with the 2B. The W20 rule (finalist - S2m lower bound
above -1.0) is **not met** with either model; the point estimates favour R7. The evidence gain of 7.6 points
hit@4 shrinks in accuracy because the readers often answer without the labelled slide. The 4B is right 90% of the
time when the slide is shown and 67-68% when it is missed. Frames themselves matter a great deal: R7 beats
question-only by 35.9 points (+30.9, +40.8) with the 4B.

## What happens next

- **W21** (human evidence pilot on 100 dev2 questions) still needs the owner and the supervisor's consent.
- **W22** freezes R7 (settings `r7.setting` zsum_1-1-1) with the commit and file hashes.
- **Joint confirmation run.** The fresh cohort is opened once, in the joint confirmation run with the v5 branch
  (FOUNDATION section 6). R7 enters it as the v4 finalist.

## Note added 2026-11-29 (the results above are unchanged)

An ablation on dev2 (`reports/v5/checks.md`) narrows finding 1. Showing four *different* slides is not a source of
the gain: allowing repeats gives +0.2 (+0.0, +0.6). Reading the slide text is one of two main sources: hit@4 falls by
5.6 points without it (-9.2, -2.0) and by 6.8 without the picture score (-9.2, -4.5). R7 without slide text is not
clearly better than S2m (+2.0, -2.2 to +6.1). No single score beats S2m; the gain comes from combining them.

Also noted on 2026-11-30: "98.5%" and "18.5%" in finding 2 are on all 530 questions, while 81.0 in the table is on the 501
questions of types T1-T3. v5 is closed as well (`docs/v5/CLOSED.md`).
