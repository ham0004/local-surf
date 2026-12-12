# Research log, v5 (branch `framework-4-states`)

One dated step per task. Each step says what was done, the command, where the output is, the result (development
and test never in one table) and the decision. New terms are defined where they first appear. The plan is in
`docs/v4/FOUNDATION.md` (shared) and `docs/v5/DIRECTION.md`. The finished study's log is
`docs/v3/research_log.md`.

## Step 1 (2026-11-17): branch opened; plan and code skeleton written; nothing run

- **Why this branch.** The finished study searched the video by time: score seconds, propose frames, pick four.
  Its best system had no candidate frame in the labelled slide interval for 11.0% of lecture test questions, and
  its trained parts showed no confirmed gain over a training-free rule. This branch tries a different unit. A
  slide lecture is a short list of **visual states** (one slide build as shown). Index each state once per
  lecture (a clean frame, the text on it, the speech that belongs to it), score every state for a question, and
  show the frames of the best four different slides.
- **What was checked before planning (read-only; three web searches on 17 November).**
  - Cutting lectures into slides and indexing them is published (PreMind, arXiv 2503.00162; Video-RAC). Pairing
    slides and transcript by time is published (COSER, arXiv 2504.19406). OCR and speech text as retrieval aids
    are published (Video-RAG, arXiv 2411.13093). Lecture QA under a single-GPU budget exists (CourseTimeQA, arXiv
    2512.00360). So the state index itself is not a contribution.
  - The simple version of this pipeline is the foundation's baseline R7. The branch is therefore defined as
    "what beats R7".
- **Plan (details in `docs/v5/DIRECTION.md`).**
  - B0 = R7. Then, each kept only if it gains on dev2: soft alignment of speech to states with lag (M1, B1);
    build-aware "what changed" evidence and frame rule (M2, B2); a small ranker trained on lecture data with
    evidence-bearing labels and hard negatives from the same slide (M3, B3); a speech-to-slide similarity learned
    from unlabeled lectures (M4, B4); pairs of states only if the human pilot shows the need (M5, B5).
  - A fallback to the time-based rule R5 for lectures that are not slide-like, fixed in advance.
  - Gates H0 to H3 and a closing rule are written before any result exists.
  - The fresh lectures are opened once, in one run shared with branch `framework-3-upgrade`.
- **What exists now.** The plan file; skeleton code in `src/videoqa/v5/` and `scripts/v5_states.py` (functions
  raise `NotImplementedError`); specifications as tests in `tests/test_v5_states.py`; the shared foundation
  skeleton from `framework-3-upgrade` (commit `6672558`).
- **Commands run.** `pytest` on the test files with the GPU hidden (expected failures only, plus the guard test)
  and a compile check. No data was downloaded, no model was loaded, the GPU was not used.
- **Result.** None. This step produced a plan only.
- **Next.** Wait for Phase 0 on `framework-3-upgrade` (states and OCR for old dev and train lectures, baselines
  R6 to R8), merge it, then P1 (index) and P2 (B0 must reproduce R7).

## Step 2 (2026-11-26): merge of the finished v4 work; plan after the three-model review

- **V0 merge.** `git merge framework-3-upgrade` (33b4880): v4 foundation, R7 frozen, W21 packets, free analyses.
  Tests: v4 22 passed; v5 skeleton 8 expected failures (not implemented yet).
- **Review.** Claude (Fable 5.2) and Codex (GPT-6.2) reviewed branches 3 and 4 in two rounds; Gemini could not be
  reached (free Flash models overloaded, Pro not on the free tier). Their agreed plan and the builder's dev2
  analyses are in `docs/v5/PLAN_2026-11-26.md`, which amends DIRECTION.
- **Main facts behind the plan** (dev2, v4 step 13): showing the labelled slide raises correctness by 31.5 points
  within a question (figures +22.0); R7's gain over S2m is found only on questions whose words appear on the slide
  (no overlap: R7 - S2m -6.5 (-15.0, +2.3), 139 questions, mostly figures); OCR glues words; foundation gates H0 and H1 fail.
- **Changes to the plan.** M4 dropped; M5 conditional on W21; M3 deferred; M2 reduced to the frame rule; M1 kept as
  an ablation. New: N1 OCR word repair, N2 overlap-aware fusion, N3 figure-region score (after W21). Settings are
  chosen on train2; dev2 is development data and is looked at once.

## Step 3 (2026-11-26): B0 = R7, N1 kept, N2 dropped (train2 cross-validation)

- **Code.** `src/videoqa/v5/wordfix.py` (N1), `src/videoqa/v5/fusion.py` (N2), `scripts/v5_run.py` (harness),
  `scripts/v5_refs.py` (V1 references); drafted by Codex from specs in `collab/`, reviewed and run by the builder.
  Tests `tests/test_v5_n1n2.py`: 5 passed.
- **P2 check.** `v5_run.py b0`: the harness reproduces the frozen R7 dev2 selection exactly (0 mismatches of 530).
- **N1 OCR word repair.** Glued OCR tokens (6+ characters, not in the vocabulary) are split by a word-frequency
  segmentation; vocabulary = transcripts of the training lectures (old train + train2). 2 settings.
- **N2 overlap-aware fusion.** If no state covers at least tau of the question's words, the slide-text weight drops
  to alpha. 9 settings.
- **Result, train2 (490 questions T1-T3, 99 lectures), 5-fold cross-validation over lectures, hit@4:**
  | Variant | CV hit@4 | minus B0 (80.6) | Decision |
  |---|---|---|---|
  | N1 | 82.2 | +1.6 (+0.4, +3.0) | kept (keep_original) |
  | N2 | 81.4 | +0.8 (+0.0, +1.8) | dropped (below +1.0) |
  | N1 + N2 | 81.4 | +0.8 (-0.8, +2.4) | dropped |
  Settings in `docs/v5/settings.json`. dev2 not looked at.
- **Next.** M1 (lagged speech window; content-weighted lines) and the M2 build frame rule on top of N1, train2.

## Step 4 (2026-11-26): M1 and M2 dropped on train2; the single dev2 look (V4)

- **Code.** `src/videoqa/v5/align.py` (`lagged_speech`, `content_speech`), `src/videoqa/v5/builds.py`
  (`chain_final_times`), harness variants; drafted by Codex, reviewed (R5's text score is pointwise, so scoring a
  subset of grid times is exact) and run here. Tests: 8 passed.
- **train2 5-fold CV, on top of N1 (82.4 hit@4 on all train2):** M1a lagged speech window -0.8 (-1.8, +0.0),
  16 settings; M1b content-weighted lines -1.0 (-2.9, +0.8), 3 settings; M2 final-build frame +0.0 (it changed no
  hit). All dropped (`docs/v5/settings.json`). Speech alignment is not where R7 loses.
- **dev2, once (`reports/v5/dev2_variants.md`):** the only kept part, N1, against B0 (= R7):
  | Group | questions | B0 | N1 | N1 - B0 |
  |---|---|---|---|---|
  | T1-T3 | 501 | 80.6 | 81.8 | +1.2 (-0.2, +2.7) |
  | T1 / T2 / T3 | 290 / 138 / 73 | 87.2 / 61.6 / 90.4 | 89.0 / 61.6 / 91.8 | +1.7 / +0.0 / +1.4 |
  | no word overlap | 139 | 51.8 | 54.7 | +2.9 (-0.8, +7.0) |
  | T4 (first slide), descriptive | 29 | 58.6 | 79.3 | +20.7 (+6.9, +35.7) |
  The keep rule (+1.0 with a lower bound above zero) is **not met** on dev2, and gate H3 (+1.5) is not met.
- **Status.** No v5 part beats R7 on dev2. The one remaining bet is N3 (a figure-region picture score), which the
  plan ties to the W21 pilot: it is tried only if the reviewers find that figure misses are ranking errors on
  legible slides. If N3 is not tried or fails, the closing rule applies and the paper is the analysis paper.

## Step 5 (2026-11-26): W21 reviewer form and answer ingestion

- `scripts/w21_review.py form` writes an offline reviewer page (`review.html` + `packets.js`, no question ids, no
  automatic labels, no network) into `runs/v4/review/dev2/`. A reviewer picks a pseudonym (H1-H3), marks per question
  the legible states, whether more than one state is needed and whether the key is right; only then the transcript
  excerpt opens, for "answerable from text alone". Answers autosave in the browser and are exported as one file.
- `scripts/w21_review.py ingest --files a.json b.json [--tiebreak c.json]` hashes and stores each file on receipt,
  computes reviewer agreement (kappa), the human-automatic disagreement rate (stop rule 15%), the two-state share
  (M5 threshold 10%) and the text-alone share with Wilson intervals, and writes `reports/v4/human_evidence_dev2.json`
  (pseudonymous). Drafted by Codex; tests 3 passed; the builder widened the page for the 2,560 px sheets.
- Reviewer pack: `runs/v4/review/w21_reviewer_pack_dev2.zip` (100.5 MB; form, packets, sheets, README; no labels).
  Local only. Waiting for the owner's reviewers.

## Step 6 (2026-11-26): V1 floor and ceiling of answer accuracy (dev2, Qwen3-VL-4B)

`scripts/v5_refs.py` (frozen v4 answer stage; four frames, no transcript). U4 = four evenly spaced frames (hit@4
28.9); ORACLE = midpoints of up to four labelled spans, filled with R7's frames (hit@4 100). 1,060 calls.
| Condition | T1-T3 (501) | T1 | T2 | T3 | not guessable (194) |
|---|---|---|---|---|---|
| question only | 49.5 | 53.1 | 45.7 | 42.5 | 18.0 |
| U4 (no selection) | 63.7 | 67.2 | 60.1 | 56.2 | 46.9 |
| S2m | 84.0 | 89.0 | 73.2 | 84.9 | 74.7 |
| R7 | 85.4 | 90.3 | 73.2 | 89.0 | 76.8 |
| ORACLE (slide always shown) | 90.2 | 94.5 | 79.0 | 94.5 | 83.5 |
Paired: R7 - U4 +21.8 (+17.2, +26.2); ORACLE - R7 +4.8 (+2.5, +7.2); on not-guessable questions ORACLE - R7
+6.7 (+1.8, +11.8) and R7 - U4 +29.9 (+21.6, +37.6).
- **Reading.** Frame choice is worth 26.5 points between no selection and perfect selection; R7 already takes 21.8
  of them (82%; S2m 77%). (Corrected 2026-11-30: "at most 4.8 points remain" was too strong. ORACLE shows interval
  midpoints plus R7's frames, it is a reference and not an upper bound, and its gain has an interval up to +7.2.) On figure questions the
  labelled slide gives 79.0 against R7's 73.2: both finding and reading the figure limit T2 (wording corrected
  2026-11-29; the first version said reading was the only bottleneck).

## Step 7 (2026-11-29): corrections

A self-check after a power cut (no data lost; the PC restarted on 28 November) found these errors in steps 2-6, in
the plan and in the v4 log. They are corrected in place and marked.
1. **Consent wording** (v4 log step 12): it claimed more than the owner reported. Nothing is collected until clear.
2. **Word overlap:** "-6.5" has an interval of (-15.0, +2.3); no loss is proven, and no cause was tested.
3. **T2 bottleneck:** both finding and reading, not reading alone.
4. **Keep rule:** DIRECTION section 3 uses state_hit@4; hit@4 was used. On state_hit@4: N1 train2 CV +1.6 (+0.4, +3.0),
   N2 +1.0 (+0.0, +2.1), M1a +0.0 (-1.2, +1.3), M1b -1.4 (-3.6, +0.8), N1 dev2 +1.2 (-0.2, +2.8). No decision changes.
5. **dev2:** its misses were studied before N1 and N2 were designed. The "single look" was the first look at the
   variants, not a look at untouched data.
6. **H0:** the exception was recorded in v4 step 5 (12 of 12 sampled unmatched boundaries are real visual changes).
7. **S2m timing:** its encoders ran on the GPU, not the CPU (v4 log step 11).

## Step 8 (2026-11-29): V2, ablation and miss analysis (`scripts/v5_checks.py`, `reports/v5/checks.md`)

No model calls; development data; nothing chosen.
- **V2, slide cutting. Decision: continue with the v4 states under a written waiver.** H0 stays failed (F1 0.676
  against 0.75; its gold marks fewer changes than there are). H1 stays failed: some state's shown frame lies in the
  interval for 92.8% (old dev), 93.3% (train2) and 94.0% (dev2) of questions, against 97%; representative or middle
  frame together 96.1, 96.5 and 96.8. Showing middle frames instead does not help R7 on dev2 (-1.0, -3.0 to +1.0).
  (Corrected 2026-11-30: 30 of R7's 97 dev2 misses, not 6, have no state frame in the interval; step 10. The waiver
  therefore does not rest on that number: it is a cost decision, and 6 points of hit@4 are out of R7's reach.)
  The steps 3 and 4 results hold for these states only.
- **Ablation (dev2, hit@4; R7 80.6, S2m 73.1).** Without picture 73.9 (-6.8, -9.2 to -4.5); without slide text 75.0
  (-5.6, -9.2 to -2.0); without speech 78.4 (-2.2, -4.3 to -0.2); repeats of a slide allowed 80.8 (+0.2). Alone:
  picture 71.1, slide text 68.3, speech 60.1. No single score beats S2m; the combination does (+7.6, +3.0 to +12.2).
- **R7's 97 misses (T1 37, T2 53, T3 7).** Right slide ranked 5-8: 29; ranked 9 or lower: 34; no state frame
  inside the interval: 30 (for 24 of them a state labelled as the right slide was shown, so the state label and the
  interval disagree); right slide shown at another time: 4. (Corrected 2026-11-30, step 10.)
- **W21 form.** Checked in headless Chrome (validation, locking, autosave, export, image size). Two faults in the
  answer scoring fixed: "none legible" by both reviewers counted as a disagreement, and a later tie-breaker file was
  refused. Tests 5 passed. M3AV is CC BY-NC-SA 4.0; the source videos keep their owners' rights.

## Step 9 (2026-11-30): reworded questions, hidden options, same-machine timing

`scripts/v5_reworded.py`, `reports/v5/reworded.md`; dev2, 501 questions T1-T3, development data.
- **Reworded questions** (Qwen3-VL-4B, local; 495 of 501 reworded): S2m 73.1 to 70.5 (-2.6, -5.6 to +0.2), R7 80.6 to 79.4
  (-1.2, -2.6 to +0.0); R7 - S2m +9.0 (+3.9, +14.2). It is a mild rewording: 78.6% of the content words stay, options change
  in 4.4% of questions, and the overlap with the source slide's text falls only from 0.217 to 0.205. It is not a leakage
  test. A sample of 25 rewordings was read: no changed meaning found; a full check was not made.
- **Options hidden from both systems:** S2m 60.9 (-12.2), R7 71.3 (-9.4); R7 - S2m +10.4 (+5.5, +15.4), T2 +14.5 (+6.3,
  +22.6). S2m's locator was trained with options, so its drop may be too large. Against S2m with options, R7 without
  options is -1.8 (-6.6, +2.9). Both systems depend on the options.
- **Timing, nothing else on the GPU, 150 questions, question to four decoded frames:** S2m 0.97 s, R7 0.08 s. R7 also
  needs the frame text once per video (2.1-3.7 s per video minute on the CPU, three lectures), so it saves time only
  after enough questions on a video: about 47 to 84 for a 20-minute talk with the CPU reader.
- **A mistake in the runs.** After a closed session the first job chain was still alive when S2m was started again; two
  copies overlapped briefly and one stopped with a cuDNN error. All 530 pools load, S2m's rebuilt frames equal the
  saved ones where the question was unchanged (6 of 6), and on 150 original questions (150 of 150). The first timing
  table came from that run and was replaced by the clean one.

## Step 10 (2026-11-30): error-finding review; v5 closed

Reviewers: Claude Fable 5.2 and Gemini 4 Neon (results), Gemini 4 Argon (code). GPT-6.2 Astra stopped without an answer
(account out of credits). Answers: `collab/meeting_2026-11-30/` (local, word for word). Each claim was checked first.
- **Confirmed and fixed:** the miss table tested state_hit first (6 became 30); "at most 4.8 points remain"; the timing
  table; the within-question effect counted some questions several times (now +31.8, +25.3 to +38.4; T2 +22.8, +14.9 to
  +30.6; 360 reader-question pairs); the W21 tie-breaker overwrote fields both reviewers agreed on; a kept N2 would have
  been lost from the final v5 system (no effect, N2 was not kept).
- **Confirmed, no effect on a decision:** M1b's window was chosen on all of train2 (could only help M1b); N1's word list
  includes held-out train2 transcripts.
- **Checked and not confirmed:** the ablation's filling rule (it can never add a slide, all are ranked already); 98
  against 99 lectures (questions exist for 98); "not guessable" circular (set by Nemotron, not by the reader); ORACLE
  invalid (four frames for every question, T4 not in the table); the overlap table's state lookup (same groups).
  "98.5 and 18.5" in the v4 closing document are on 530 questions, 81.0 is on 501.
- **Decision.** v5 is closed (`docs/v5/CLOSED.md`). In `settings.json` N1 is marked kept from train2; it failed the dev2 rule
  and is not a finalist.
- **Main claim agreed:** R7 shows a labelled answer frame more often than S2m on machine-generated multiple-choice lecture
  questions. Not to be claimed: better or equal answers, freedom from leakage, a 12-fold end-to-end speed-up.

## Step 11 (2026-11-30): rules fixed before two robustness experiments on dev2 (nothing run yet)

Design advice: Gemini 4 Neon and Gemini 4 Argon, independently (GPT-6.2 unavailable; local notes `design_neon.md`,
`design_argon.md`). dev2 is development data; both experiments are descriptive and choose no system.
- **E1, second answer-model family.** Ministral-3-3B-Instruct-2512-BF16 (Apache 2.0, revision
  ef287ce8b4b5f858eaf679e9d6402265beb8624f), run by the unchanged v4 answer stage on the saved frames: question only, U4,
  S2m, R7, ORACLE; 501 questions T1-T3 (T4 is answered too and reported apart). Same prompt, frames, greedy decoding and
  scoring. *Validity check:* ORACLE - question only must be at least +15 points; otherwise the model is called unsuitable
  and SmolVLM2-2.2B-Instruct is tried once. *Primary:* R7 - S2m accuracy, paired bootstrap over lectures. "Gain shown":
  interval above zero. "Not shown": interval contains zero, whatever the point value. Secondary: ORACLE - R7, T2 alone.
- **E2, stricter rewording.** Phi-4-mini-instruct (on disk, not Qwen) rewrites stem and options. Locked and kept verbatim:
  numbers, formulas, single letters, acronyms, capitalised names, quoted text, options of at most three words. Accepted
  only if locked tokens are unchanged, four different options remain, and at least 40% of the unlocked content words of
  the question with options are gone; up to three tries; otherwise the question is left out (not replaced). *Primary:*
  R7 - S2m hit@4 on the accepted questions, reworded, next to the same questions as written. *Statement allowed:* "the lead
  survives a stricter rewording" only if the reworded interval is above zero and at least 150 questions are accepted.
  Overlap with the source slide's text before and after is reported. 50 accepted rewordings are read for meaning. It is a
  robustness check, never a leakage test. Rejected advice: keeping only rewordings that Qwen still answers (that selects
  questions by the answer model).

## Step 12 (2026-11-30): E1 result, a second answer-model family (Ministral-3-3B)

`scripts/v5_reader2.py`, `reports/v5/reader2_dev2.md`; 2,650 answers, no failures; S2m and R7 frames identical to the Qwen
run (digests).
| Condition (501 questions T1-T3) | accuracy | refused |
|---|---|---|
| question only | 9.4 | 364 |
| U4 | 37.7 | 215 |
| S2m | 72.3 | 61 |
| R7 | 76.6 | 38 |
| ORACLE | 82.2 | 21 |
- **Validity check passed** (ORACLE - question only +72.9), but it is easy to pass here: a refusal counts as wrong, and the
  model refuses 364 of 501 questions without frames.
- **Primary: R7 - S2m +4.4 (0.0, +8.6). Not shown**, by the rule fixed in step 11: the registered estimator (seed 20261101)
  gives a lower bound of exactly 0.0, so the interval contains zero. Four other seeds gave lower bounds of 0.0, 0.19, 0.20
  and 0.20; the registered one counts. T2 alone +8.7 (+0.7, +16.1), secondary and uncorrected.
- **Much of the difference is refusals** (38 against 61). On the 416 questions both answered, R7 83.9 and S2m 83.2; that
  subset is chosen by the answers, so it does not show that the frames give no better answers (wording softened after
  the review, step 13).
- **Run notes.** The first start stopped with a CUDA "unknown error" before any answer (cause unknown; no driver reset in the
  Windows log); the second ran through. A tokenizer warning was checked: all 530 prompts are tokenised identically with and
  without the suggested fix. One stop request did not stop the job; there was only one copy.

## Step 13 (2026-11-30): E2 result (stricter rewording) and the check of E1 and E2

`scripts/v5_reworded2.py`, `reports/v5/reworded2.md`.
- **E2.** 327 of 501 questions have an accepted rewording (T1 172, T2 106, T3 49). 60.6% of the unlocked content words are gone;
  an option changed in 19.9%; overlap with the source slide's text 0.194 to 0.162. hit@4: S2m 74.0 to 70.3 (-3.7, -7.5 to +0.3), R7
  80.1 to 77.4 (-2.8, -5.0 to -0.6). **R7 - S2m +6.1 (+0.6, +11.6) as written, +7.0 (+2.1, +12.2) reworded.** The rule of step 11 is
  met: the lead survives a stricter rewording.
- **Limits.** Locked labels and most options stay. On the 65 questions with a changed option R7 - S2m is +6.2 (-6.2, +18.3) as
  written and +1.5 (-7.6, +11.1) reworded: too few to say anything. Not a leakage test.
- **50 rewordings read** (hash order), by the builder and independently by Gemini 4 Neon: meaning changed in 3 (11, 36, 44) and
  in 6 (4, 11, 30, 35, 36, 44); 11 more doubtful for Neon. Two models read them, no person has.
- **Review** (Gemini 4 Neon: results; Gemini 4 Argon: code; answers word for word in `collab/meeting_2026-11-30/`). Confirmed:
  T4 was not reported (added: question only 13.8, U4 31.0, S2m 69.0, R7 75.9, ORACLE 75.9; 29 questions); the lock check
  accepted parts of words (2 of 327; without them +7.4, +2.3 to +12.6); R7's timing uses transcript embeddings made once per
  lecture while S2m computes its line scores per question. Not confirmed: the embedding cache is keyed by the text itself.
- **Answer parsing** (`videoqa.answerer.parse_option_letter`, unchanged since the finished study). Argon found that a refusal
  that mentions a letter is read as an answer and that "answer" followed by a lower-case letter stops with an error.
  Effect on saved answers: none of the 7,014 Qwen replies checked on dev2; 22 Ministral replies. With refusals tested first:
  R7 - S2m +4.2 (-0.2, +8.4), still not shown. The registered scoring is kept; the final test must either keep it and report
  both, or fix it in the protocol before any answer. The finished M3AV study (10,524 saved answers, read-only scan): none
  affected. Older benchmarks were not scanned.

## Step 14 (2026-11-30): first paper draft

`docs/v5/paper_draft.md`: an analysis paper built from the verified numbers; development results are marked; the confirmation
section stays empty until the single run. Not reviewed yet.

## Step 15 (2026-12-05): data-quality meeting; cleaning rules fixed before the cleaned evaluation

Reviewers on the generated dev2/train2 questions: Claude Fable 5.2 and Gemini 4 Neon answered (`collab/meeting_2026-12-05/`);
Gemini 4 Argon returned no answer twice; GPT-6.2 had no credits. Automatic checks: `reports/v5/question_audit.md`
(`scripts/v5_question_audit.py`): 51% of dev2 questions answered from text alone in all three option orders, the key is the
longest option in 39%, answer positions balanced, no near-duplicates.
- **Agreed by both:** no wrong key proven in 40 read questions, but about 10% doubtful; picture-in-picture questions (the
  speaker's webcam) whose slide label means little; T4 questions that need one slide; give-away options; general-knowledge
  questions; answers said aloud outside T3; T3 missing from the 40-question sample (bad luck of the hash order: 12 T3 in
  the first 100).
- **Rejected:** "the trained selector suffers from CHI-only training". S2m was trained on the old train set (CHI 681, NIH 241,
  Ubi 110, IPP 72, MLS 43). train2 is CHI-only, but it chose only dropped settings.
- **Already answered:** "rerun the selectors without the options in the query" is v5 step 9 (R7 - S2m +10.4, +5.5 to +15.4).
- **Cleaning rules, fixed before running `scripts/v5_clean.py`:** drop T1-T3 questions that name an inset, corner, banner,
  webcam, headshot, shirt, wearing, person, people, photo or photograph (picture-in-picture or decoration), and questions
  whose correct option is said aloud in the source segment (all its content words occur in the speech). Report also the
  not-guessable part (guess_hits <= 1). Descriptive, development data.
- **Planned changes to the human check:** stratified sample (30 T1, 30 T2, 25 T3, 15 T4), questions on whether the stem
  identifies one slide, whether a T4 question needs both slides, and whether a T3 answer is spoken. Thresholds: wrong or
  ambiguous key above 10%, or not tied to the slide above 15%, makes the set unusable for that purpose.

## Step 16 (2026-12-05): cleaned evaluation (`reports/v5/clean_dev2.md`)

Rules of step 15 applied: 45 picture-in-picture or decoration questions and 111 with the answer said aloud removed (4 both);
349 clean T1-T3 questions remain, 218 of them guessable from text.
- **Finding the slide:** R7 - S2m +10.3 (+4.8, +15.9) on the clean set, against +7.6 before cleaning; options hidden from both
  +12.3 (+6.6, +18.4); clean and not guessable +11.5 (+2.4, +21.1). By type: T1 +13.0 (+5.9, +20.2), T2 +8.7 (-2.2, +18.9), T3
  +4.6 (-7.6, +15.7). CHI +12.7 (+5.8, +19.7); other sources +6.9 (-1.9, +15.9).
- **Answers, R7 - S2m on the clean set:** Qwen3-VL-4B +3.4 (-0.6, +7.6), Qwen3-VL-2B +3.4 (-1.1, +8.0), Ministral-3-3B +6.9
  (+1.7, +12.0). The cleaning was decided after these questions had been studied, so none of this is a confirmation; it says the
  lead does not come from the flagged questions and that answers move in the same direction once they are removed.
- **For the final test:** apply the same two filters when the fresh questions are generated (in the protocol before generation),
  add a guessing check with the answer model, and draw the human-check sample stratified by type.

## Step 17 (2026-12-05): human-check pack, version 2

`scripts/w21_packets2.py` builds `runs/v4/review/dev2_v2/` (not in git): 100 dev2 questions stratified by type (30 T1, 30 T2, 25 T3,
15 T4), hash order within a type, not-guessable and guessable in turn (47 not guessable); 65 lectures. The cleaning flags of step 15
are in `auto_labels.json` only. The form (version 2) adds one question: does the question point to one specific slide (not to
something on screen all the time)? The scorer reads form version 2 and the new field. Tested in headless Chrome; tests 5 passed.
Reviewer pack: `runs/v4/review/w21_reviewer_pack_dev2_v2.zip` (no labels). Version 1 stays unused. Thresholds from step 15: wrong
or doubtful key above 10%, or not tied to the marked slide above 15%, means the questions are not fit as they are; T4 is
dropped as a group if fewer than 70% need both slides.

## Step 18 (2026-12-06): design meeting on weighted fusion, a meaning-based slide-text score and speech for the answer model

Owner's proposal: (A) add a fourth, meaning-based slide-text score to R7 with tuned weights; (B) pass the teacher's speech to the
answer model when its meaning-match with the question passes a threshold. Reviewers, independently: GPT-6.2 Astra (credits
back), Claude Fable 5.2, Gemini 4 Neon (`collab/meeting_2026-12-06/`). The owner's idea of setting the threshold on test data
was replaced by settings chosen on train2 only.
- **Agreed by all three:** A is worth one cheap test, expected gain 0 to about 1.5 points, risk on figure questions (the
  meaning-based slide text alone scores 44.2 on T2); re-tuning weights is tuning, not a contribution (the old grid is flat);
  B is sound, but the current questions can show only harm, because spoken answers were filtered out; the strongest
  contribution is a new, human-checked set of questions that need speech, or slide and speech together, with a 2x2 table
  (frames / frames + speech, by question kind). Correction from GPT and Fable: R8's 87.4 on old dev used OCR and speech text;
  OCR text alone was 86.2.
- **A, rules fixed before running `scripts/v5_dense.py`:** 12 settings (Fable's list; (BM25, speech, picture, dense) with
  1-1-1-0 = R7, three that add dense, two that keep the total text weight, one that replaces BM25, four that vary other
  weights, and max(BM25, dense)). Choice on train2 by 5-fold cross-validation over lectures, ties to R7 then the smaller dense
  weight. Advance one setting to a single dev2 run only if the cross-validated gain over R7 is at least +1.5 with a lower
  bound above zero and T2 loses no more than 1 point; on dev2 keep it only at +1.0 with a lower bound above zero and T2 not
  negative. Otherwise R7 stays and the grid is reported as a robustness table.
- **Next, if A stops:** the speech-needed question set (pilot of 30, then 150-200, validated by question-only, frames-only and
  transcript-only answers and a human check of 50), then B on train2 with a harm check on the current questions.

## Step 19 (2026-12-06): fourth score, result on train2 (`reports/v5/dense_train2.md`)

12 weight combinations of (BM25, speech, picture, dense) on train2, 490 questions. The owner's version, the new score added with a
small weight: 1-1-1-0.25 +0.4 (-0.8, +1.7); 0.75-1-1-0.25 +1.2 (+0.0, +2.7). Best on all of train2: 1-1-2-0.5, +2.0 (+0.2, +4.0).
Cross-validated estimate of choosing among the 12: 81.8 against R7 80.6, **+1.2 (-0.4, +3.0)**; T2 +2.1 (-2.1, +6.3). Below the rule of
step 18 (+1.5 with a lower bound above zero): **stop; R7 stays**; dev2 not run. The feared loss on figure questions did not appear.
Next: B (threshold-gated speech for the answer model) and the speech-needed question set.

## Step 20 (2026-12-07): learned fusion weights by gradient descent (rule fixed before running)

Owner's question: can an algorithm find the optimal weights instead of a grid? Short meeting (`collab/meeting_2026-12-06b/`):
GPT-6.2, Fable 5.2 and Gemini 4 Neon agree that one try is reasonable, the expected extra gain over the grid is about 0 to
+1 point (flat surface, small data; S8 contained this case), the speech threshold should be a simple pre-registered cut-off
with a sentence cap, chosen on training lectures with speech-needed questions, and the speech-needed set comes first.
`scripts/v5_learnw.py`: four non-negative weights (BM25, speech, picture, dense), per-question softmax over the lecture's states,
cross-entropy on the accepted states, L2 towards (1,1,1,0) with strength from {0.01, 0.1, 1, 10} chosen by inner 4-fold lecture CV,
outer 5-fold lecture CV on train2 (folds of step 19). Keep rule: at least +1.5 over R7 with a lower bound above zero and T2 losing no
more than 1 point; then one dev2 run. One run, no retries.

## Step 21 (2026-12-07): learned weights pass train2; dev2 rule fixed before the single dev2 run

`reports/v5/learnw_train2.md`: regularisation 0.1 in all five folds; weights stable (BM25 0.55-0.59, speech 0.63-0.70, picture
1.07-1.17, dense 0.34-0.41). Cross-validated hit@4 82.9 against R7 80.6: **+2.2 (+0.4, +4.2)**; T2 +3.6 (-0.8, +8.3). The step 20 rule
is met. dev2 rule (as step 18): weights fitted on all of train2 with 0.1, run once on dev2; keep only at +1.0 or more with a lower
bound above zero and T2 not negative. dev2 is development data that has been inspected, so a pass is development evidence; the
claim needs the fresh test.

## Step 22 (2026-12-07): learned weights on dev2, single run (`runs/v5/eval/dev2_learnw.json`)

Weights fitted on all of train2 (BM25 0.57, speech 0.66, picture 1.11, dense 0.37). dev2, 501 questions T1-T3: hit@4 83.0 against R7
80.6, **+2.4 (+0.8, +4.2)**; T2 +5.1 (+0.6, +10.5). The step 21 rule is met. This is also above gate H3 (+1.5 over R7). It was run after v5
was closed (2026-11-30) at the owner's request, with rules fixed before each step; whether it becomes a v5 finalist for the fresh test
is put to the reviewers with an independent check of `scripts/v5_learnw.py`. dev2 had been inspected, so this is development evidence.

## Step 23 (2026-12-07): review of R7-L; decision; freeze

Reviewers (`collab/meeting_2026-12-07/`): GPT-6.2 Astra and Claude Fable 5.2 answered; Gemini 4 Neon produced no answer three times
(its read-only mode blocked a command it tried; "Argon" is no longer offered).
- **Code:** both found no leakage and no result-changing bug. Notes: decisions use values rounded to 0.1 (both runs clear the gates
  by more); states without OCR text get -1.0 in the dense score, so it partly encodes "has text"; bge-small revision was unpinned
  (now pinned in the freeze); 300 optimiser steps without a convergence check.
- **Credibility:** development evidence; expected gain on new lectures +1 to +2; the learned ratios resemble the grid's best on
  train2, so it is a second look rather than an independent finding; seven ideas were tried on train2 in all.
- **Decision (builder, between the two advices):** R7-L enters the fresh test as a second declared contrast (C2: R7-L - R7, Holm over
  C1 = R7 - S2m and C2); R7 stays the headline system. Protocol draft amended. Frozen: `docs/v5/freeze_r7l.json` (full-precision
  weights, commit, file hashes, encoder revision, history). Next: the train2-only ablation of what drives the gain (dense weight
  fixed at 0; picture weight alone), before the paper describes the mechanism.

## Step 24 (2026-12-07): what drives R7-L (train2 only; `scripts/v5_learnw_ablate.py`)

Same nested-CV gradient descent with the dense score removed: weights BM25 0.62-0.67, speech 0.66-0.73, picture 1.15-1.24 in every
fold; CV hit@4 82.0 against R7 80.6, **+1.4 (-0.2, +3.2)**, against +2.2 (+0.4, +4.2) with the dense score. Reading: about two thirds
of the gain comes from re-weighting (more weight on the picture score), the rest from the meaning-based slide-text score, which is
what lifts the interval above zero. The difference between the two variants was not tested directly; this is descriptive.

## Step 25 (2026-12-09): supervisor's permission for the human check

The owner reports that the supervisor gave all permissions asked for (ethics: no further approval needed or granted, consent
form, group members as reviewers, showing M3AV frames). The owner keeps the written answer and the signed consent forms; they
are not in the repository. The human check (W21, version 2 pack, stratified 100 questions) may start: H1 and H2 work alone,
H3 settles disagreements; scoring with `scripts/w21_review.py ingest`; rules of steps 15 and 17.

## Step 26 (2026-12-09): T5 pilot (spoken answers), result: stop and redesign (`reports/v5/t5_pilot.md`)

Rules: `docs/v5/T5_pilot.md` (fixed before any call). 38 segments tried (one per train2 lecture), 38 generator calls. Filters: 30 kept,
5 format, 2 copied from the speech, 1 answer on the slide. Validation with Qwen3-VL-4B on the 30: speech only right 28, slide only
right 21, question only right 24. Kept (speech right, slide wrong): 7, i.e. 18% of tried segments, **below the go rule of 30%**; 4 of the 7
are also guessable from the question alone. Reading: the speech does carry the answers (28 of 30), but the generator's wrong options are
easy to rule out and the slide often shows the answer too. Next: redesign the prompt and the selection of segments (a meeting first),
then a second pilot under new fixed rules.

## Step 27 (2026-12-09): T5 redesign; pilot 2 rules fixed (`docs/v5/T5_pilot2.md`)

Meeting `collab/meeting_2026-12-09/`: GPT-6.2 and Fable 5.2 agree that the pilot failed on guessability (20 of the 21 questions the
slide answered were also answered from the question alone), not on missing spoken content, and both advise one more pilot. Merged
design: ask for one specific spoken fact (number, name, choice, example, talk-specific result), matched and equally believable wrong
options, a skip option, stricter segment selection (the speech must add something), code checks on lengths, stem-key overlap and
absolute words, and validation in two option orders (speech right both times; slide frame and question alone wrong both times). Go:
at least 10 of 38 kept, question-only accuracy at most 45%, speech-only at least 80%, at most 2 of 10 read defective. If it fails,
spoken answers are scoped out of the thesis as a limitation.

## Step 28 (2026-12-09): T5 pilot 2, first run invalid (empty replies); rerun of the affected questions

24 of 38 generator replies were empty: the model's reasoning used the whole 4,096-token limit (finish "length", 4,096 reasoning
tokens) and wrote no answer, so they failed the format check. One test call with 16,000 tokens finished normally (3,179 tokens).
This is a code limit, not a design result. Fix: limit raised to 16,000; the 24 empty replies removed from the cache and redone; the
14 real replies kept; design and rules of `docs/v5/T5_pilot2.md` unchanged. The first run's files are kept as `*_run1_backup.jsonl`.
First run, for the record: 9 passed the filters, 2 kept.
- Call cap raised from 60 to 80 (free service; the 2 test calls and the reruns used it up); no other change.

## Step 29 (2026-12-09): T5 pilot 2, valid result: go rule not met; spoken answers scoped out (`reports/v5/t5_pilot2.md`)

All 38 replies now real (no empty reply). 26 passed the code filters (4 copied from the speech, 3 answer on the slide, 2 format, 2 skips,
1 lengths). Validation with Qwen3-VL-4B on the 26: speech only right 92%, slide only right 27%, question only right 50%. Kept by all checks
in both option orders: **6 of 38 (16%)**. Go rule (at least 10 kept, question-only at most 45%, speech-only at least 80%): **not met**
(kept and question-only fail; speech-only passes). By the rule fixed beforehand, spoken-answer questions are scoped out of this thesis
and reported as a limitation: the speech does carry the answers (92%), but the generator could not write enough questions that are both
specific to the speech and hard to guess. The threshold experiment for passing speech to the answer model is therefore not run.

## Step 30 (2026-12-11): full review of the dev2 questions by three reviewers (`reports/v5/dev2_review.md`)

**Why.** Before this step only 40 of the 530 dev2 questions had been read by a reviewer (step 15). The owner asked for all of them to be
reviewed by the project's three reviewers. Rules were fixed and committed before any call (`docs/v5/dev2_review.md`, `ccb79f9`).
- **Run.** `scripts/v5_review_dev2.py packets` wrote six batches (`collab/review_dev2/`): question, options, marked key, type, OCR and
  speech of the source slide (and of the partner slide for T4), and the slide image path. Claude Fable 5.2 (six agents, one per
  batch), GPT-6.2 Astra (`codex exec`, read-only) and Gemini 4 Neon (`agy`, plan mode, from a copy of the batches and images)
  answered independently; answers in `runs/v5/review_dev2/`. GPT-6.2 answered batches 1-3 (266 questions) and then stopped with
  "workspace is out of credits"; by the fixed rule, batches 4-6 needed both remaining reviewers to agree. Gemini's first runs of
  batches 2-3 returned nothing (it tried a terminal command, which non-interactive mode denies); the prompt was changed to file
  reading only and batches 2-6 were rerun. All 530 have votes from at least two reviewers.
- **Majority defects (at least two reviewers):** key doubtful or wrong 0.9% (T4 3.4%); a second defensible option 1.1%; not tied to
  one slide 4.7% (T2 15.9%); giveaway 16.0%; answerable from general knowledge 10.9%; answer said aloud 36.0% of T1/T2 (T1 48.3%);
  T4 not needing both slides 75.9% of 29. Flagged (any majority defect): 286 of 530. Agreement between reviewers per field 88-100%.
- **Against the step 15 thresholds.** Keys: 0.9%, far below 10%: the keys hold. Not tied to one slide: 4.7% overall, below 15%, but
  T2 is at 15.9%, just above. T4: only 24% need both slides, below 70%: T4 is dropped as a group (it was already reported apart).
  The main problems are not wrong keys but questions that can be answered another way: said aloud, giveaway wording, general knowledge.
- **Check on the reviewers.** The builder read 20 flagged questions (hash order) against the question, options, speech and the
  reviewers' notes: all 20 flags hold (every said-aloud flag has at least 3 of 4 key words in the speech). Slide images were not
  reopened for this check.
- **Rerun, descriptive (dev2 has been inspected):** R7 - S2m hit@4 on all 501 T1-T3 +7.6 (+3.0, +12.2); on the 239 not flagged
  +12.6 (+5.3, +19.8); without label defects only (key, second option, slide tie; 468) +7.7 (+2.9, +12.6). By type, not flagged:
  T1 +20.4, T2 +10.0 (+0.0, +20.6), T3 +0.0. Answers, R7 - S2m on the not-flagged questions: Qwen3-VL-4B +5.4 (-0.4, +11.2),
  Qwen3-VL-2B +3.3 (-2.8, +9.5), Ministral-3-3B +7.1 (+0.4, +13.7).
- **Reading.** The lead in finding the slide does not come from flawed questions; it is larger without them. Answers move the same way
  and only one reader's interval clears zero, after a filter chosen once the data had been seen, so this is not a confirmation.
- **For the fresh test:** add the said-aloud, giveaway and general-knowledge checks to question generation, drop T4 unless regenerated
  with a check that both slides are needed, and keep the human check (steps 17, 25).

## Step 31 (2026-12-11): T5 pilot 3, spoken-answer questions written by hand; frozen before validation

**Why.** Pilots 1 and 2 failed on guessability; the owner judged the generator to be the weak part and asked for the questions to be
written by hand. Rules fixed before writing (`docs/v5/T5_pilot3.md`, `ccb79f9`): same segment rule, filters, validation and go rule as
pilot 2; 38 new train2 lectures (none used in pilots 1-2); the defect reading by two reviewer models because the builder wrote them.
- **Writing.** The builder read the speech, OCR and, where risky, the slide frame of each segment and wrote 20 questions; 18 segments
  were skipped (every spoken fact was on the slide or easy to guess). Two drafts were changed before freezing because their slide
  frames printed the answer (43.5% on a bar chart; a 6,000 axis on a fold-change chart). No answer model was called.
- **Frozen.** `docs/v5/T5_pilot3_written.jsonl`, sha256 `270b2c47...59cd`, commit `3df9a2e`. Code filters (`scripts/v5_t5c.py check`),
  one pass, no revision: **20 of 20 passed** (pilot 2: 26 of 38 passed, 2 of them skips excluded).
- **Validation pending.** Qwen3-VL-4B needs the GPU, which another project's job held; it runs only once the GPU has been idle for
  five minutes (one GPU job at a time).

## Step 32 (2026-12-11): T5 pilot 3 validated: 4 of 38 kept, go rule not met; T5 stays out of scope

**Result.** Qwen3-VL-4B, greedy, two option orders, on the 20 frozen questions (`reports/v5/t5_pilot3.md`). Right in both orders:
speech only 85%, slide only 30%, question only 15%. Kept (speech right in both orders, slide and question wrong in both): **4 of 38**
(pilot 1: 7, pilot 2: 6). The go rule needs at least 10, so it fails on the numbers part; the defect reading of kept questions cannot
change that and was not run.
- **Why questions were dropped (16):** slide frame alone gave the answer in 10 (in at least one order), the question alone in 7,
  speech alone was not enough in 3 (some have two reasons). The code filter on OCR overlap (G2) passed all of them: the slide does not
  print the answer, but the reader picks it from the slide's topic.
- **Reading.** Three ways of writing the questions (generator, generator with tighter prompt, by hand) all keep 4 to 7 of 38. The limit
  is the data, not the writer: in these talks, what is said and not shown is rarely a fact that cannot be guessed from the slide. The
  step 29 decision stands: spoken-answer questions are a stated limitation, not a question type of the benchmark.

## Step 33 (2026-12-11): fresh-test protocol draft updated with the dev2 review's findings

`docs/v4/confirmation_protocol_DRAFT.md`: T4 is not generated for the fresh lectures; code filters before any fresh question is used:
answer said aloud (all types), picture-in-picture wording, and a guess check with the answer model (flag, report results with and
without the flagged questions). Giveaway and general-knowledge judgements stay with the human check of 300 fresh questions.

## Step 34 (2026-12-12): human check sent out; published methods chosen for the fresh test

- **Human check (W21).** The Drive folder was shared (viewer) with the three group members and each got a plain-language email.
  H1 and H2 check the same 100 dev2 questions alone; H3 checks the 50 stricter rewordings of step 13 now
  (`scripts/w21_reword_pack.py`, page `runs/v4/review/reword_check/reword_check.html`, answers `w21_reword_answers_H3.json`) and
  settles the H1/H2 disagreements later. Deadline 15 December 2026.
- **Published methods (meeting: Claude Fable 5.2, GPT-6.2 Astra, Gemini 4 Neon; the owner asked for the newest methods).** No
  published method had been run on these lectures. All three reviewers chose **QCA** (arXiv 2607.00983, code released),
  **FOCUS** (arXiv 2510.27280, code released) and **ColQwen2 v1.0** (one screenshot per R7 slide state, top 4). Q-Gate
  (arXiv 2604.17422) is optional: its default gate calls GPT-4o, so only its local `equal` strategy is allowed. Uniform frames
  stay in the table. Dropped with the reason stated: ReQuest (more than four frames seen in its second pass), FORTE and ProbFaS
  (no code), CourseTimeQA (withdrawn by its authors), LectQA-Vid RAG (no code).
- **Rules agreed by all three.** Authors' code and defaults; the only change is the 4-frame budget, each change logged; methods
  fixed now and none dropped after its dev2 score; no tuning on dev2; versions pinned; same question text and reader prompt for
  every system. In the fresh test the published methods are descriptive (paired intervals over lectures); the tested family stays
  C1 and C2. A 4-frame budget is below the range the authors tested, which is stated. Before the fresh test: a full practice run
  on dev2, rules for short lectures and ties, and the primary reader named.

## Step 35 (2026-12-12): published methods installed and adapted (QCA, FOCUS, ColQwen2), dev2 runs started

`scripts/v6_external_prep.py` (manifest, scoring), `scripts/v6_external_select.py` (QCA, FOCUS),
`scripts/v6_external_colqwen.py` (ColQwen2). Code in `third_party/` (not tracked): QCA 2c7a46d, FOCUS d469757, AKS
(for FOCUS's BLIP head). Environments: `third_party/.venv_sel` (QCA, FOCUS), `third_party/.venv_col` (ColQwen2).
- **Same for every system.** Query = `io.qo_text(question, options)`, the text R7 and S2m use; 4 frames; dev2, 530
  questions (T1-T3 scored). Nothing is tuned; authors' defaults otherwise.
- **Forced changes.**
  - torch 2.11 + CUDA 12.8 instead of the pinned torch 2.2.1 + CUDA 12.1 (the old build does not run on the RTX 5060 Ti).
  - decord cannot read the VP9 lecture videos, so frames are decoded with PyAV through a reader with decord's interface
    (frame i = first frame at or after i / fps).
  - One LAVIS file serves both: AKS's `blip_image_text_matching.py` (FOCUS's "itm-e" head) plus a head "itm-qca"
    that returns the visual tokens, which is the change QCA's README prescribes.
  - QCA: BLIP visual tokens per 1 fps frame computed once per lecture and reused across its questions (same arithmetic
    as the per-question forward); the authors' main loop reproduced around their unchanged functions.
  - FOCUS: frames of a batch decoded in one pass; one RNG seeded 42 over the manifest order.
  - ColQwen2: one page per R7 slide state (representative frame, native 640x360); top 4 distinct slide identities
    (R7's rule). It shares R7's slide boundaries.
- **Notes.** BLIP's text input is cut at 35 tokens, so long question-with-options texts are truncated for QCA and FOCUS
  (the authors' model). The 4-frame budget is below every author's tested range (QCA and FOCUS examples use 64).
- **Smoke test** (5 questions, one lecture): both return 4 frames; QCA about 20 s per lecture, FOCUS about 15 s per
  question (about 132 frames scored).
- **Later forced changes (2026-12-12).** QCA ran out of GPU memory on the long NIH lectures (about 3,700 frames each);
  visual tokens are now computed 16 frames at a time and scored against every question of the lecture before the next
  batch (same fp32 numbers), with per-lecture saving and resume. ColQwen2: the newest `transformers` loads hub kernels
  (liger) that need triton; turned off with `use_kernels=False` (speed only).

## Step 36 (2026-12-12): published methods on dev2; ColQwen2 on our slide states is the strongest system

Report `reports/v6/external_dev2.md`; picks in `runs/v6/external/`. R7-L's picks were rewritten from its stored weights
(`scripts/v6_r7l_dump.py`, no refit; hit 83.0 reproduced). dev2 T1-T3, 501 questions, hit@4, minus R7 (95% interval,
lectures resampled). Development data, descriptive.

| System | hit@4 | minus R7 |
|---|---|---|
| ColQwen2 on our slide states | 87.2 | +6.6 (+3.8, +9.5) |
| R7-L | 83.0 | +2.4 (+0.8, +4.2) |
| R7 | 80.6 | - |
| S2m | 73.1 | -7.6 (-12.2, -3.0) |
| FOCUS | 71.7 | -9.0 (-14.1, -3.8) |
| QCA | 65.3 | -15.4 (-20.8, -10.0) |

- ColQwen2 minus R7-L: +4.2 (+1.7, +6.7). By type, R7 / R7-L / ColQwen2: T1 (290) 87.2 / 89.0 / 93.4; T2 (138)
  61.6 / 66.7 / 70.3; T3 (73) 90.4 / 90.4 / 94.5. Ahead or tied on every source (MLS rests on 22 questions). Only
  ColQwen2 hits 34 questions; only R7-L hits 13.
- QCA and FOCUS select from raw video, so they compare whole pipelines; ColQwen2 ranks R7's states with R7's pick rule,
  so it compares scorers. It is labelled "ColQwen2 on our slide states" everywhere.
- **Meeting 2026-12-12** (`collab/meeting_2026-12-12/`). GPT-6.2: fair, no leakage; claim (a) R7-L as method with
  ColQwen2 given equal weight; keep C1, C2; check states against uniform frames. Fable 5.2: fair, no leakage; claim (b)
  slide states plus a page retriever, if states help; keep C1, C2 and add C3 (ColQwen2 on states minus R7-L) and C4
  (states minus uniform frames) by dated amendment before the fresh test; run the check on train2. Gemini 4 Neon: fair as a scorer comparison, a
  hybrid against QCA and FOCUS; claim (b) if states help; C1, C2, C3 = states minus uniform, C4 = ColQwen2 minus R7-L
  (optional). All three ask for the same check, so it is fixed here before scoring (step 37).

## Step 37 (2026-12-12): rule for the slide-state check (fixed before scoring)

Question: do slide states help a page retriever, or would evenly spaced frames do as well?
- **Data.** train2, T1-T3 (490 questions, 99 lectures), not dev2.
- **Arm S (states).** ColQwen2 v1.0, exactly as step 36: one page per slide state (representative frame), top 4
  distinct slide identities.
- **Arm U (uniform).** Same model, query and k. A lecture with N slide states and video length D gets N pages at times
  (j + 0.5) * D / N, j = 0..N-1 (same page count, so the same compute). Top 4 pages by score; no slide identities.
- **Measure.** hit@4 of S minus U, paired bootstrap over lectures, 95% interval.
- **Decision.** States help if the lower bound is above zero: then claim (b) (slide states plus a page retriever; R7 and
  R7-L as the CPU-only variant) and amend the fresh test to C1-C4 with Holm over four. Otherwise claim (a): ColQwen2 is
  the stronger scorer, R7-L the cheap option, C1-C2 unchanged and ColQwen2 descriptive. No other variant is scored.

## Step 38 (2026-12-12): slide states help the page retriever; claim (b) adopted; fresh-test plan amended

`runs/v6/external/check_train2.json` (`v6_external_prep.py check`). train2 T1-T3, 490 questions, 99 lectures.

| ColQwen2 pages | hit@4 |
|---|---|
| Slide states (one pick per slide) | 88.6 |
| Evenly spaced frames, same count | 80.4 |
| Difference | +8.2 (+4.6, +11.8) |

- Rule of step 37 met (lower bound above zero), so claim (b): slide states as the retrieval unit with a page retriever as
  the scorer; R7 and R7-L are the CPU-only variant. Fresh-test draft amended (section 3b): C1, C2 unchanged, C3 =
  ColQwen2 on states - R7-L, C4 = states - evenly spaced frames, Holm over four.
- Review (GPT-6.2, `collab/meeting_2026-12-12/gpt_check_review.md`): valid; it recounted 434 and 394 hits from the saved
  picks, matched every uniform time to its rule, found no key or span input; without the 1 s tolerance the gap is +9.6.
  Limit: the gain mixes state placement with one pick per slide; it cannot be credited to either alone.
