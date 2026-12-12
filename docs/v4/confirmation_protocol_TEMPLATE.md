# Confirmation protocol for the fresh lectures (TEMPLATE; not in force)

Copy this file to `docs/v4/confirmation_protocol.md` and fill every bracket **before** any fresh question is
generated. From then on nothing in it changes. The run happens once (FOUNDATION section 6).

## 1. What is frozen
- v4 finalist: [name], `docs/v4/freeze.json` sha256 [..], commit [..]
- v5 finalist: [name], `docs/v5/freeze.json` sha256 [..], commit [..] / or: v5 closed on [date], `docs/v5/CLOSED.md`
- Best baseline chosen on dev2: [R5 | R6 | R7 | R8 | R9], setting [..]
- Cohort file `data/m3av2/cohorts.json` sha256 [..]; fresh lectures: [n]
- Prompts `docs/v4/prompts.md` sha256 [..]
- Answer models: Qwen3-VL-4B and [second model], prompt and preprocessing as in dev2 runs

## 2. Data
- Questions are generated for the fresh lectures after this file is committed, with the frozen prompts, about
  6 slides per lecture, call ledger cap [n].
- Expected size: at least 1,200 kept questions on about 200 lectures. If fewer than 900 are kept, the run still
  happens once and the report states the smaller size; no second generation round.
- Human evidence labels: 300 questions drawn by hash, two reviewers each, a third for disagreements, collected
  after the systems ran, reviewers blind to system outputs.

## 3. Primary measure and declared family
- Primary: labelled-interval hit@4 on all fresh questions of types T1 to T3.
- Family (Holm within it):
  - C1: v4 finalist − best baseline
  - C2: v5 finalist − best baseline
  - C3: v5 finalist − v4 finalist
  (drop C2 and C3 here, in writing, if v5 was closed; drop C1 and C3 if v4 was closed)
- Statistics: FOUNDATION section 5, unchanged.

## 4. Secondary and descriptive (no correction, labelled as such)
- S-src hit@4; state_hit@4; verified-evidence hit@4 on the human-labelled 300; T4 complete hit.
- Answer accuracy with both answer models; question-only and transcript-only controls.
- By question type, by "not guessable", by source, by repeated-slide and build-chain groups.
- S2m and R5 re-run unchanged, for continuity with the finished study.
- Search work and cost per system.

## 5. Failure rules (in code before the run)
- A failed system answer counts as wrong. A failed control answer is unknown. Nothing is retried.
- Allocator cap and memory log from the first call; an out-of-memory error is recorded as a failed answer.

## 6. What will be said for each outcome
- Interval above zero and Holm p below 0.05: "confirmed gain of [x] points over [baseline]".
- Interval contains zero: "no confirmed difference"; never "equal".
- Negative: reported the same way as a gain.
