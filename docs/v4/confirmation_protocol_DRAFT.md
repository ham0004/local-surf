# Confirmation protocol for the fresh lectures (DRAFT of 2026-11-30; not in force)

Not in force until it is copied to `docs/v4/confirmation_protocol.md` after review and the owner's agreement. No fresh
question has been generated and no fresh video downloaded. It fills `confirmation_protocol_TEMPLATE.md`.

## 1. What is frozen
- v4 finalist: R7 (`docs/v4/freeze.json`, code at c4d73ea; zsum 1-1-1; frame text by RapidOCR 1.4.4 on the CPU).
- v5: closed on 2026-11-30 (`docs/v5/CLOSED.md`). Amendment of 2026-12-07: R7-L (learned weights, `docs/v5/freeze_r7l.json`),
  added after the closure at the owner's request with rules fixed before each run (v5 log steps 18-22), enters as a second contrast.
- Comparison system: S2m, the finished study's system, unchanged; its code and checkpoint hashes go here. Both systems
  run in one harness.
- Known limit of R7: gates H0 and H1 failed; on dev2, 30 of its 97 misses had no state frame in the interval.
- Cohort: the 200 lectures of `fresh` in `data/m3av2/cohorts.json` (some may fail to download; attrition is reported).
- Answer models: Qwen3-VL-4B and Qwen3-VL-2B, as on dev2. They are one family; this is a stated limit.

## 2. Data
- Questions are generated after this file is in force, with the frozen prompts, about 6 slides per lecture. Expected:
  about 1,000 (dev2 gave 5.1 T1-T3 questions per lecture), fewer with video attrition. The run happens once with
  whatever is kept, and reports the size. Model, prompt and filter versions are pinned by hash.
- T4 (two slides) is not generated for the fresh lectures (dev2 review, v5 log step 30: only 24% of dev2 T4 questions needed both
  slides).
- Filters added before generation (v5 log steps 15 and 30), applied by code to every fresh question and reported with counts:
  (a) answer said aloud: all content words of the key occur in the source segment's speech, for every type, not only T3;
  (b) picture-in-picture: the question names an inset, corner, banner, webcam, headshot, shirt, person or photo;
  (c) guessable: Qwen3-VL-4B, question and options only, right in both of two option orders; such questions are kept but flagged,
      and every result is also reported on the unflagged part.
  Giveaway wording and general knowledge are judged only in the human check of 300 questions, not by code.
- Human evidence labels on 300 questions, drawn by the hash rule before the systems run, reviewers blind to system
  outputs, if the consent question is settled.

## 3. Declared contrasts (amended 2026-12-07)
- C1 (headline): R7 - S2m, hit@4. C2: R7-L - R7, hit@4. Holm over C1 and C2. R7 stays the headline system; T2 for C2 is secondary.

## 3b. Amendment of 2026-12-12 (before any fresh question exists; prompted by a dev2 result)
- Prompted by v5 log steps 36-38: ColQwen2 v1.0 ranking R7's slide states beat R7-L on dev2 (+4.2, +1.7 to +6.7), and on
  train2 slide states beat evenly spaced frames for the same model (+8.2, +4.6 to +11.8; rule fixed before scoring).
  The paper's claim becomes: slide states as the retrieval unit, scored by a page retriever; R7 and R7-L are the CPU-only
  variant.
- C1 and C2 stay exactly as above. Added: C3 = ColQwen2 on slide states - R7-L, hit@4, two-sided. C4 = ColQwen2 on slide
  states - ColQwen2 on evenly spaced frames (step 37 rule: same page count per lecture, (j + 0.5) * D / N, top 4 pages).
  Holm over C1-C4.
- Frozen for C3 and C4: `scripts/v6_external_colqwen.py` (vidore/colqwen2-v1.0, bf16, query `io.qo_text`, top 4 distinct
  slide identities, `use_kernels=False`); hashes to be added with the others.
- C4 measures state placement and one-pick-per-slide together; the paper may not credit the gain to either alone.
- QCA and FOCUS stay descriptive (whole pipelines on raw video, BLIP text cut at 35 tokens, 4 frames below the authors'
  tested range).

## 3a. Original primary test (before the amendment)
- R7 - S2m, labelled-interval hit@4, all fresh T1-T3 questions; 95% percentile interval, lectures resampled, 10,000
  draws. "Confirmed" if the interval is above zero. A gain under 3 points (gate G1) is called small.
- R7 is also the best baseline on dev2, so the template's C1 (finalist - best baseline) would compare R7 with itself.
  C1-C3 are dropped for that reason. C2 and C3 have no v5 finalist.

## 4. Secondary (no correction, labelled as such)
- Answer accuracy, 4B and 2B: R7 - S2m, all questions. Non-inferiority margin: 1.0 point, as registered for dev2. The
  margin is not loosened after dev2 missed it.
- Not-guessable questions (guess_hits <= 1) as a pre-specified subgroup.
- R7 - S2m in the zero-overlap group (no question or option word in the source slide's OCR text), and in the groups
  0-0.25, 0.25-0.5, above 0.5. R7 - S2m with the options hidden from both systems.
- Reworded questions: robustness only, never called a leakage test. A non-Qwen model rewrites stem and options;
  overlap before and after is reported and 50 rewordings are read by a person.
- Ablation of R7: without slide text, without picture, without speech. S-src hit@4, state_hit@4, question types, source.

## 5. Expected power (normal approximation from dev2 half-widths, scaled by lectures 98 -> 200; optimistic if dev2
effects are optimistic)
| Test | dev2 result | expected half-width | chance to pass if the dev2 value is true |
|---|---|---|---|
| hit@4, lower bound > 0 | +7.6 (+3.0, +12.2) | 3.2 | about 99% |
| accuracy 4B, lower bound > -1.0 | +1.4 (-1.6, +4.4) | 2.1 | about 61% |
| accuracy 2B, lower bound > -1.0 | +1.2 (-2.2, +4.6) | 2.4 | about 44% |
So the accuracy rule may fail from size alone. The result is then reported as "not shown", never as "equal".

## 6. Failure rules
A failed system answer is wrong; a failed control answer is unknown; nothing is retried; no second generation round.
A lecture without OCR or features counts as a miss for both systems; no lecture is dropped silently.
Answer parsing: registered parser, plus a second table with refusals tested first (v5 log step 13). A parser error counts
as a wrong answer.

## 7. Open before this is in force
Consent answer; file hashes; a third reviewer (GPT-6.2 did not answer on 2026-11-30); owner's agreement.
