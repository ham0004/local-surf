# Research log, v4 (branch `framework-3-upgrade`)

One dated step per task. Each step says what was done, the command, where the output is, the result (development
and test never in one table) and the decision. New terms are defined where they first appear. The plan is in
`docs/v4/FOUNDATION.md` and `docs/v4/DIRECTION.md`. The finished study's log is `docs/v3/research_log.md`.

## Step 1 (2026-11-17): branch opened; plan and code skeleton written; nothing run

- **Why this branch.** The finished study (branch `framework-2`, v3) ended with these lecture results on its test
  set: the pipeline with the trained locator (S2m) puts a frame inside the labelled slide interval for 79.4% of
  questions, the training-free fusion rule R5 for 79.8%, and neither trained head showed a confirmed gain over
  careful rules. The post hoc loss table says S2m loses the slide before the pick for 11.0% of questions and at
  the pick for 9.6%. This branch upgrades the same pipeline at those two places.
- **What was checked before planning (read-only, no model loaded).**
  - No selector in v3 ever read the text on the frames. The OCR switch existed in the code and was off
    (`FrozenEncoders(use_ocr=False)`; v3 log: "OCR off (no rule selector uses it)").
  - The lecture questions were generated from the slide's own OCR text, so a word match on frame text is an
    obvious baseline that was never run.
  - M3AV's official split has 901 train, 99 dev and 113 test lectures. v3 tried 300 train lectures (297 kept
    questions), 98 dev and 113 test. **601 official-train lectures are unused.** They can give a fresh held-out
    set, a second development set and about twice the training data.
- **Plan (details in the two plan files).**
  - Shared Phase 0: new cohorts by hash; slide states from the dense features; OCR of state frames on the CPU;
    questions of four types with a guessability record; baselines R6 (OCR word match), R7 (simple fusion of OCR,
    speech and picture scores), R8 (dense text), R9 (page retriever, optional); metrics; a human evidence check
    with enforced independence.
  - Upgrade: audits of where S2m loses the slide (A1); a state-aware fused picker (S6); wider candidates at R5's
    decode budget (S7); a picker trained on lecture data, kept only if it beats S7 by 1.5 points on dev2 (S8).
  - Gates G0 to G3 and a closing rule are written before any result exists.
  - The fresh lectures are opened once, in one run shared with branch `framework-4-states`.
- **What exists now.** The two plan files; skeleton code in `src/videoqa/v4/`, `scripts/v4_foundation.py`,
  `scripts/v4_upgrade.py` (functions raise `NotImplementedError`; `guard.py`, which keeps CPU stages off the GPU,
  is implemented); specifications as tests in `tests/test_v4_foundation.py` and `tests/test_v4_upgrade.py`.
- **Commands run.** `pytest` on the two test files with the GPU hidden (1 passed, the rest expected failures) and
  a compile check. No data was downloaded, no model was loaded, the GPU was not used.
- **Result.** None. This step produced a plan only.
- **Next.** FOUNDATION F0, F1, then F3 and F4 on the old dev and old train lectures (CPU), then baselines R6 to
  R8 on old dev and gate G0.

## Step 2 (2026-11-21): skeleton deepened for hand-over; file formats checked; nothing run

- **Why.** The owner will have smaller models implement the upgrade. The skeleton must leave them no choices to
  invent: exact file formats, exact settings lists, one job at a time.
- **Checked on the real files (read-only, CPU, no model loaded).**
  - Old candidate pools: `pool.json`, `emb.npz` and one PNG per candidate; about 9 candidates per question; 514
    dev pools for S2m. OCR text in the pools is empty (OCR was off).
  - R5's ranking: `runs/m3av/vsi/dev_lam0.5_qo_max.json`, up to 96 times per question.
  - Dense features: `times` and `emb` (float16) per lecture for dev (96) and test (112); none for train.
  - Saved hits per question for every old system: `reports/m3av/hits_dev.json`.
  - Train questions have no visible spans (the visibility filter was not applied to train).
- **Added to the plan.**
  - U8: trigram matching that survives OCR mistakes, agreement and genericness features.
  - U9: hedged selection (round-robin over routes, rank fusion, and a greedy "at least one right" rule for the
    trained picker), with audit D4 to measure its room first.
  - U10: cue-word features for the trained picker only.
  - Rule S7-nh: drop the trained locator from the upgraded pipeline if candidates without it are within 0.5
    points on old dev.
  - A reproduction check (W04): recomputed hits of S1, S2m, R4 and R5 must equal the saved ones for all 514 dev
    questions before any new number is used.
- **Written.** `docs/v4/WORK_ORDERS.md` (22 jobs, W01 to W14 need no GPU, network or new data),
  `docs/v4/prompts.md` (question types T1 to T4 and the guessability record; frozen at the first generation
  call), `docs/v4/settings.json`, `docs/v4/confirmation_protocol_TEMPLATE.md`; skeleton modules `io.py`,
  `fuzzy.py`, `hedge.py`, `grids.py` (the settings lists; data, not a skeleton); new stages `repro` and `ablate`;
  new test specifications.
- **Commands run.** `pytest` on the two v4 test files with the GPU hidden (2 passed, 16 expected failures); a
  compile check. No experiment was run.
- **Result.** None.
- **Next.** W01, then W02 to W14 in order, on the CPU.

## Step 3 (2026-11-21): W01 environment; the CPU guard did not work on Windows and is fixed

- **Done.** OCR dependency declared: `uv add --optional models "rapidocr-onnxruntime==1.4.4" --no-sync`, then
  `uv sync --inexact --extra models --extra dev`. The lock file only gained packages (rapidocr, onnxruntime
  1.32.0, opencv-python, pyclipper, shapely, flatbuffers, protobuf, six); no existing package changed version.
  `onnxruntime-gpu` is not installed; onnxruntime offers only the CPU (and Azure) providers.
- **Bug found and fixed.** `videoqa.v4.guard.force_cpu()` set `CUDA_VISIBLE_DEVICES` to an empty string. On
  Windows an empty value deletes the variable from the real process environment (Python still shows "" in
  `os.environ`), so CUDA saw every GPU: `torch.cuda.is_available()` printed `True` after `force_cpu()`. The guard
  now sets `"-1"` (constant `guard.HIDDEN`), which hides every GPU on Windows and Linux. The guard test was changed
  to expect `"-1"`; this is a correction of the designer's own specification, not a relaxed test.
- **Commands.** `uv run pytest tests/test_v4_foundation.py tests/test_v4_upgrade.py -q`;
  `uv run python -c "from videoqa.v4.guard import force_cpu; force_cpu(); import torch; print(torch.cuda.is_available())"`;
  an OCR smoke test on a drawn line of text.
- **Checks.**
  | Check | Result |
  |---|---|
  | tests | 2 passed, 16 expected failures (skeleton) |
  | `force_cpu()` hides the GPU | pass after the fix (`False`); failed before it (`True`) |
  | OCR runs on the CPU | pass: "Learning rate decay 0.01" read back exactly |
- **Owner's instruction (2026-11-21).** The GPU may be used for this project. One GPU job at a time still holds;
  GPU stages still need `--gpu-ok yes`.
- **Result.** No experiment; environment only.
- **Next.** W02 loaders.

## Step 4 (2026-11-21): W02 loaders, W03 measures, W04 the frozen systems reproduce exactly on old dev

- **Owner's instruction.** Run the project, not only the skeleton; the GPU is free for this project.
- **W02 loaders.** `src/videoqa/v4/io.py` implemented; `src/videoqa/v4/textenc.py` added (cached MobileCLIP, MPNet
  and bge-small text embeddings under `cache/v4/text_emb/`). Check `scripts/v4_check_io.py`: 1,147 / 514 / 853
  questions; every dev and test lecture has a transcript and a feature file; every question has an S2m pool, saved
  hits for S1, S2m, R4, R5 (both measures) and an R5 ranking. All passed.
- **Correction found while checking.** S-src in the frozen study uses the visible spans **clipped** to the source
  segment (`scripts/m3av_hits.py:source_spans`), not the spans lying wholly inside it. `io.spans(strict=True)` now
  clips, and a test fixes this.
- **W03 measures.** `metrics.py` implemented. `paired_difference` and `holm` import the frozen functions (same seed
  20261101; the plan's new seed was dropped so that every contrast matches the finished study). Check on old dev:
  | Contrast (old dev, 514 questions, 96 lectures) | Recomputed | Frozen report |
  |---|---|---|
  | L2: S2m - S1, hit@4 | +6.8 (+3.1, +10.7), p = 0.0006 | identical |
  | L1: S2m - R5, hit@4 | +1.0 (-2.9, +4.7), p = 0.64 | identical |
- **W04 reproduction.** `scripts/v4_upgrade.py repro --cohort dev` (CPU, MobileCLIP text tower on the CPU).
  Output `reports/v4/repro_dev.md`; recomputed selections in `runs/v4/selections/<system>/dev.json`.
  | System (old dev) | Questions | hit@4 agrees | S-src agrees | hit@4 | S-src |
  |---|---|---|---|---|---|
  | S1 | 514 | 514 | 514 | 70.2 | 64.6 |
  | S2m | 514 | 514 | 514 | 77.0 | 71.6 |
  | R4 | 514 | 514 | 514 | 75.1 | 70.4 |
  | R5 | 514 | 514 | 514 | 76.1 | 71.6 |
  These are the development numbers every new system on old dev is compared with.
- **Tests.** 6 passed, 15 expected failures.
- **Decision.** The data path and the statistics are trusted. Continue.
- **Next.** W05 cohorts, then W06 states.

## Step 5 (2026-11-21): W05 cohorts, W15 videos, W06 slide states, W09 embedding check

- **W05 new cohorts.** `scripts/v4_foundation.py cohorts`. The 601 official-train M3AV lectures that the finished
  study never tried were split by sha256("m3av2:" + id), stratified by source:
  | Cohort | Lectures | CHI | NIH | Ubi | IPP | MLS |
  |---|---|---|---|---|---|---|
  | fresh (sealed) | 200 | 122 | 41 | 18 | 10 | 9 |
  | dev2 | 100 | 61 | 20 | 9 | 5 | 5 |
  | train2 | 301 | 185 | 61 | 26 | 15 | 14 |
  File `data/m3av2/cohorts.json` (sha256 of the lists ec60661a...). **Speaker rule not applied:** M3AV ships no
  speaker ids; across all 1,113 lectures there are 0 duplicate paper DOIs and 0 duplicate video URLs, so no two
  lectures are the same talk, but a speaker may give two talks. Speaker separation of fresh lectures is unverified
  and every report must say so.
- **W15 videos** (done early, because W06 needs train videos). `videos` stage, yt-dlp, 12 downloads in parallel,
  360p picture stream (format 605, as in the finished study). dev2: 99 of 100; train2: 301 of 301; the 60
  train lectures for tuning: 59 of 60. The three failures are "downloaded file is empty" (dropped, not replaced).
  `data/m3av2/attrition_videos.json`. Fresh videos are not downloaded.
- **W06 slide states.** Dense MobileCLIP features (2 s grid, GPU) for the 59 train lectures. Boundaries where the
  embedding change exceeds tau_b; runs under 4 s join the next state. Tuned on the 59 train lectures against
  M3AV's annotated segment boundaries (allowed on train only).
  - **Correction during the job.** The first tuning gave F1 0.368. Diagnosis: 97.6% of annotated boundaries lie
    within 4 s of a predicted one, but the predicted ones were a median 1.5 s late, because a change between two
    grid frames was stamped at the later frame. Boundaries are now placed at the midpoint of the two frames.
  - Result after the correction (train, 59 lectures, 1,230 annotated boundaries, 2 s tolerance):
    | tau_b | precision | recall | F1 |
    |---|---|---|---|
    | 0.10 | 0.480 | 0.912 | 0.629 |
    | 0.20 (chosen) | 0.548 | 0.885 | 0.676 |
    | 0.30 | 0.554 | 0.786 | 0.650 |
  - **Stop rule not applied, with evidence.** The plan said stop if F1 < 0.75. A contact sheet of 12 randomly
    drawn unmatched predicted boundaries (`runs/v4/diag/fp_boundaries.png`) shows that all 12 are real visual
    changes: 5 are slide builds or slide changes that M3AV's segments do not mark, 7 are camera cuts or embedded
    video. M3AV's segments mark one image per slide, not every visual change, so precision against them
    understates the segmentation; missed boundaries (recall 0.885) are what can merge two slides into one state.
    The 0.75 threshold assumed that M3AV segments equal our states, which is false. Decision: keep tau_b 0.20 and
    continue; this exception is recorded for the auditor.
  - States cut for the 96 old dev lectures and the 59 train lectures: median 18 states per lecture (10th to 90th
    percentile 9 to 98).
- **W09 embedding check.** `scripts/v4_check_r5.py --split dev`: R5's ranking rebuilt from the v4 cache (MPNet
  lines and query, MobileCLIP option queries, GPU) matches the saved ranking: first time 514 of 514, first four
  513 of 514.
- **Decision.** Continue with OCR (W07).

## Step 6 (2026-11-21): OCR, baselines, audits and the upgraded pipeline on old dev (W07, W08, W10-W14)

All numbers in this step are on the **old development cohort** (514 questions, 96 lectures). It already chose the
finished study's settings, and here it chose the new settings too, so these are development numbers. dev2 (new
lectures, new question types) is the check.

- **W07 text on frames.** RapidOCR on the CPU, one frame per slide state (the representative frame, the most
  complete view of a slide that builds up), angle classifier off, failures retried once and otherwise recorded
  empty. Two deviations from the plan, both forced by the machine (15 GB RAM, small page file): (1) the planned
  three-scale comparison ran out of memory three times and was dropped; the scale is fixed at 1.0 because the
  detector already rescales every 360p frame to a shorter side of 736 px; (2) the middle frame is not read.
  Quality on 20 train lectures: **word recall 0.46** against M3AV's slide OCR (which reads the original
  high-resolution slide image). Below the plan's 0.6 mark: the frame-text signal is noisy.
- **W08 states.** Old dev: median 16 states and 16 slide identities per lecture; 4% of states extend a build;
  26% are "other" (fewer than 8 words: camera, video); 2 lectures have fewer than 5 slide states.
- **W10 baselines** (every setting of `grids.py`; `reports/v4/baselines_dev.md`):
  | System (old dev) | hit@4 | S-src | state_hit@4 | different states shown |
  |---|---|---|---|---|
  | S1 | 70.2 | 64.6 | 74.3 | 3.66 |
  | S2m (finished study's best) | 77.0 | 71.6 | 80.0 | 3.67 |
  | R4 | 75.1 | 70.4 | 75.7 | 2.91 |
  | R5 | 76.1 | 71.6 | 79.2 | 3.32 |
  | R6 frame-text word match (BM25, question only) | 82.5 | 78.4 | 86.6 | 4.0 |
  | R7 simple fusion over states (frame text + speech + picture, equal weights) | **89.7** | **85.8** | **94.4** | 4.0 |
  | R8 dense text (bge-small, frame text + speech, question + options) | 87.4 | 83.7 | 93.0 | 4.0 |
  Paired (hit@4, lectures resampled, uncorrected): R7 - S2m +12.6 (+8.0, +17.3); R7 - R5 +13.6 (+9.3, +18.0);
  R6 - S2m +5.4 (+0.4, +10.2).
  **Gate G0 (provisional):** row 1 applies (frame text and slide states are the main lever; everything must now
  beat R7). R7's state_hit@4 of 94.4 also meets row 3 (">= 93: selection nearly solved") for these questions,
  which all quote slide text. Whether that holds beyond text facts is the dev2 question (types T2-T4).
- **W11 audits** (`reports/v4/audit_dev.md`).
  - D1: 73 questions (14.2%) have no S2m candidate in a labelled interval; R5's 10 best states recover 79.5% of
    them.
  - D2: 45 questions (8.8%) lose the slide at the pick; in 60% of them the pool's best frame-text match was right.
  - D3: S1 and S2m show 3.6 different states on average, R5 3.3.
  - D4: each route alone (four states): frame text 78.8, picture 78.4, speech 66.9. Their union reaches 92.4, and
    the fusion R7 89.7.
- **W12 S6** (the new picker on S2m's 9-candidate pools; 12 settings): best 81.3 hit@4 (equal picture and frame
  text weights, speech 0.5), +4.3 over S2m (+0.4, +8.1). Hedged pickers (round-robin, rank fusion) did not beat the
  plain z-sum. Bound: S2m's pools contain the slide for only 85.8% of questions. Ablation: removing picture, speech
  or frame text costs 1.2, 0.8 and 1.4 points; dropping one-frame-per-slide costs 2.7.
- **W13 S7** (wider candidates, S6's setting): candidate recall 99.4% (74 candidates on average, under R5's 96).
  | Pool (old dev) | hit@4 | S-src | state_hit@4 | lost at pick |
  |---|---|---|---|---|
  | S7: S2m pool + R5 + frame-text states | 89.1 | 85.2 | 93.6 | 10.3% |
  | S7-nh: S1 picture path + R5 + frame text | 89.1 | 85.2 | 93.6 | 10.5% |
  | S7-lite: R5 + frame text only | 88.9 | 85.0 | 93.6 | 10.9% |
  The 0.5-point rule drops Head A (S7-nh - S7 0.0, -0.6..+0.6), and, applied once more, the old candidate pools
  (S7-lite - S7 -0.2, -0.6..0.0). The upgraded pipeline needs no part of the finished study's trained or
  candidate machinery; the remaining loss is at the pick (about 10%).
- **W14 reading.** S7 matches R7 (89.1 vs 89.7) but does not beat it; gate G3 (beat R7 by 1.5) is not met by any
  training-free picker. The only remaining upgrade is the trained picker S8 (W19). Whether R7's lead holds on
  figure, speech-linked and two-slide questions is tested on dev2 (W18).
- **Questions v2, dev2 (W17, in progress).** 550 kept from 704 tried on 99 lectures (T1 303, T2 142, T3 75, T4
  30); guessability and the visibility filter are running.
- **Machine limits met today.** Out-of-memory failures in OCR, feature extraction and one CUDA "unknown error"
  were all traced to RAM pressure from too many parallel jobs and orphaned worker processes from stopped runs
  (stopped after checking that their parent was gone). Rule kept from now on: at most two OCR workers next to
  one GPU job.

## Step 7 (2026-11-22): every frozen system on dev2 (W18)

dev2 is the new development cohort: 99 lectures never used to choose anything, with the new question types. All
settings were frozen on old dev before this run; nothing below chose a setting. It is still development data
(the test cohort stays sealed).

- **Questions (W17, dev2 part).** 550 generated, 530 kept after the visibility filter (T1 text fact 290, T2 figure
  or table 138, T3 speech-linked 73, T4 two slides 29). Guessability, three text-only answers per question with
  the options rotated: 284 of 550 answered correctly all three times, 203 at most once. Many generated questions
  can be answered from the text of the question and options alone, so the "not guessable" column (at most one
  correct text-only answer; 194 questions of types T1-T3) is reported next to the main measure.
- **Runs.** R5 rankings, the finished study's four systems (rebuilt with their settings unchanged into
  `runs/v4/pools_old`), R6-R8 with the settings kept on old dev, S6, S7 and its two variants. The first run of the
  old systems crashed (segmentation fault) while building R5's pools, with about 2 GB of RAM free; it resumed from
  the saved pools after the other jobs ended and finished cleanly.
- **Results** (`reports/v4/upgrade_dev2.md`; main measure on 501 questions of types T1-T3, 98 lectures; hit@4 by
  automatic labelled intervals, 1 s tolerance):
  | System (dev2) | hit@4 | state_hit@4 | T1 (290) | T2 (138) | T3 (73) | not guessable (194) | T4 both slides (29) |
  |---|---|---|---|---|---|---|---|
  | S1 | 66.1 | 67.1 | 69.0 | 50.0 | 84.9 | 66.5 | 34.5 |
  | S2m (finished study's best) | 73.1 | 74.9 | 79.0 | 53.6 | 86.3 | 72.7 | 37.9 |
  | R4 | 65.9 | 66.9 | 73.1 | 47.1 | 72.6 | 66.5 | 27.6 |
  | R5 | 70.5 | 74.1 | 77.2 | 50.0 | 82.2 | 68.0 | 37.9 |
  | R6 frame-text word match | 74.3 | 79.0 | 81.4 | 58.0 | 76.7 | 74.7 | 34.5 |
  | R7 simple fusion over states | 80.6 | 86.2 | 87.2 | 61.6 | 90.4 | 82.0 | 51.7 |
  | R8 dense text | 74.3 | 79.6 | 85.5 | 44.2 | 86.3 | 70.1 | 51.7 |
  | S6 new picker on S2m pools | 77.4 | 82.0 | 83.1 | 57.2 | 93.2 | 75.3 | 41.4 |
  | S7 | 81.4 | 86.8 | 87.6 | 63.0 | 91.8 | 82.0 | 55.2 |
  | S7-lite (kept on old dev) | 81.0 | 86.4 | 87.6 | 62.3 | 90.4 | 80.9 | 55.2 |
  Paired (hit@4, T1-T3, lectures resampled, uncorrected): R7 - S2m +7.6 (+3.0, +12.2); S7-lite - S2m +8.0 (+3.1,
  +12.7); S7-lite - R7 +0.4 (-1.4, +2.2); R8 - R7 on figure questions -17.4 (-25.5, -9.0).
- **Gates.** G1 (the kept upgrade beats S2m by at least 3 points on dev2): **met**, +8.0. G3 (the finalist beats
  R7 by at least 1.5 points): **not met** by the training-free S7-lite (+0.4 on hit@4, +0.2 on state_hit@4); it is
  decided again after the trained picker S8 (W19).
- **Reading.**
  1. The old-dev picture holds on new lectures: slide states with frame text are the main lever, and R7, a
     simple fusion with no training, is within half a point of the best upgrade.
  2. Every number is lower than on old dev (R7 89.7 there, 80.6 here). The new question types explain most of
     it: on text-fact questions (T1) R7 reaches 87.2, close to old dev; on figure or table questions (T2) every
     system stays between 44 and 63.
  3. T2 is where the routes differ most. Dense text alone (R8) collapses to 44.2, while the picture route keeps
     R7 at 61.6. A figure question is the natural target for the trained picker and for the slide-state branch
     (v5).
  4. S7-lite loses 18.5% of questions at the pick and only 1.5% at the candidates (old dev: 10.9% and 0.2%).
     The candidates are fine; choosing four of them is the problem.
  5. Two-slide questions (T4): no system shows both slides in more than 55% of them.
- **Other work.** Old train (297 lectures) and train2 (301): states, frame text and slide links done; R5 rankings
  for old train (1,147 questions). train2 questions are being generated (no guessability calls, to save budget).
- **Frame text on the GPU.** RapidOCR now also runs on the GPU (onnxruntime-gpu 1.32, CUDA 13 runtime in its own
  folder `cache/v4/ort_gpu`; the CUDA 12 build fails on this card). On 70 states of 5 train2 lectures the GPU
  word sets agree with the CPU ones at word Jaccard 0.979 (88.6% identical), at about a fifth of the time per
  frame. All caches used so far (train, train2, dev, dev2) were read on the CPU, so the reading is the same for
  training and evaluation.

## Step 8 (2026-11-22): train2 questions, the trained picker S8, answer accuracy, and the closing rule (W17, W19, W20)

- **train2 questions (W17).** The hosted question API was rate-limited (about 200 calls an hour), so train2 was
  capped at its first 100 lectures in the cohort's fixed hash order; the cap does not depend on any result. 552
  generated, 530 kept after the visibility filter on 99 lectures (T1 282, T2 140, T3 68, T4 40). No guessability
  calls for training questions (budget). R5 rankings for old train (1,147 questions) and train2 (530).
- **S8 (W19).** Training pools: S7-lite's candidates for 1,637 training questions (old train 1,147, train2 490; T4
  left out). Labels: a candidate inside the source segment's span (weight 1) or inside a valid repeat's span (0.5).
  Five folds by lecture over the 8 settings of `grids.S8_CV`; kept by cross-validation: `no_cues_64_top` (hidden
  layer 64, no cue features, top four distinct slides), CV hit@4 90.4 against 88.3 for the training-free picker
  on the same folds (`reports/v4/s8_cv.md`). Final model: three seeds on all pools.
  | S8 | hit@4 | S-src | state_hit@4 | S8 - S7-lite |
  |---|---|---|---|---|
  | old dev (514; development) | 91.2 | 87.7 | 96.3 | +2.3 (+0.8, +4.0) |
  | dev2 (530, all types) | 82.1 | 80.9 | 86.4 | +2.1 (-0.5, +4.6) |
  **Keep rule** (at least 1.5 points over S7-lite on dev2 with a lower bound above 0): **not met** (lower bound
  -0.5). On types T1-T3: S8 - R7 +2.2 (-0.2, +4.8); by type T1 +4.1 (+0.9, +7.5), T2 -2.9 (-8.1, +2.3), T3 +4.1
  (+0.0, +9.3). The trained picker gains on text facts and loses on figure questions; 70% of its training
  questions come from old train, where every question quotes slide text.
- **Gates.** G2 not met. G3, final: the finalist is S7-lite (S8 not kept), S7-lite - R7 +0.4 (-1.4, +2.2) on
  hit@4 and +0.2 (-1.6, +2.0) on state_hit@4; **not met**. The report script first took S8 as the finalist because
  its selection file existed; corrected so that the keep rule decides. **Closing rule** (DIRECTION section 6):
  `docs/v4/CLOSED.md` written; R7 is frozen as the upgrade; nothing is tuned further.
- **Answer accuracy (W20).** Each condition shows the four frames a system chose, decoded from the lecture video at
  the chosen times (no transcript); controls: question only, and 600 transcript words ranked by BM25. Same answer
  rules as the finished study (one reply per identical request, explicit abstention wrong, forced letter flagged,
  out-of-memory scored wrong). Second answer model: Qwen3-VL-2B (already on disk, Apache-2.0). The other
  candidates needed a gated licence or a new download; the hosted model wrote the questions and so cannot judge
  them. Both answer models are Qwen3-VL, which limits the generality check.
  Qwen3-VL-2B on dev2 (530 questions, 2,914 new answers, none failed, 37 min, peak 5.0 GB GPU):
  | Condition | T1-T3 | T1 | T2 | T3 | not guessable | T4 |
  |---|---|---|---|---|---|---|
  | S2m | 78.4 | 86.2 | 59.4 | 83.6 | 66.0 | 69.0 |
  | R5 | 76.2 | 82.4 | 59.4 | 83.6 | 62.4 | 62.1 |
  | R7 | 79.6 | 86.6 | 63.8 | 82.2 | 65.5 | 79.3 |
  | S7-lite | 79.2 | 86.2 | 63.8 | 80.8 | 66.0 | 69.0 |
  | question only | 43.1 | 45.5 | 34.8 | 49.3 | 23.7 | 69.0 |
  | transcript only | 50.7 | 57.2 | 39.1 | 46.6 | 31.4 | 69.0 |
  R7 - S2m +1.2 (-2.2, +4.6); S7-lite - S2m +0.8 (-2.8, +4.3). With the labelled slide shown, the 2B answers 83-84%
  correctly; with it missed, still 62-65%. An 8-point evidence gain therefore moves accuracy by about one point,
  inside the noise. **W20 rule** (finalist - S2m lower bound above -1.0): not met with the 2B.
  Qwen3-VL-4B: the first full run stopped at 349 of 530 questions (out of memory while decoding a frame, with
  another of our jobs loading at the same time); resumed alone. Results go into step 9.
- **Machine.** The 4B answerer would not load at first: GPU allocations count against Windows' commit limit, which
  the open desktop applications had nearly used up (55 of 65 GB). Two changes made it load. The allocator warm-up
  in transformers was skipped (it reserves the whole model in one block; the weights and replies do not change).
  A second train2 generator holding 4.5 GB was stopped. Two answer runs once wrote to the same records file; the
  two duplicated rows had identical replies and were removed (copy kept), and the stage now takes a lock per
  records file.

## Step 9 (2026-11-22): answer accuracy with the 4B answer model; W20 closed

- **Run.** Qwen3-VL-4B (the finished study's answerer, pinned revision) on dev2. It resumed from 349 questions and
  finished alone: 530 questions, 1,062 new answers in the second session, none failed, peak 10.1 GB GPU.
  Report: `reports/v4/qa_dev2.md` (both models; with the branch closed, the report names R7 as the finalist).
- **Accuracy** (types T1-T3, 501 questions; percent):
  | Condition | 4B T1-T3 | 4B T1 | 4B T2 | 4B T3 | 4B not guessable | 2B T1-T3 |
  |---|---|---|---|---|---|---|
  | S2m | 84.0 | 89.0 | 73.2 | 84.9 | 74.7 | 78.4 |
  | R5 | 79.2 | 82.8 | 68.1 | 86.3 | 66.5 | 76.2 |
  | R7 | 85.4 | 90.3 | 73.2 | 89.0 | 76.8 | 79.6 |
  | S7-lite | 85.4 | 90.3 | 73.9 | 87.7 | 76.3 | 79.2 |
  | question only | 49.5 | 53.1 | 45.7 | 42.5 | 18.0 | 43.1 |
  | transcript only | 57.3 | 65.5 | 43.5 | 50.7 | 32.5 | 50.7 |
  Paired (4B): R7 - S2m +1.4 (-1.6, +4.4); S7-lite - R7 +0.0 (-1.6, +1.6); R7 - question only +35.9 (+30.9,
  +40.8); on not-guessable questions R7 - question only +58.8 (+50.5, +66.5).
- **W20 rule** (finalist - S2m lower bound above -1.0): **not met** with either model (4B lower bound -1.6, 2B
  -2.2). The point estimates favour R7 with both.
- **Reading.** The 4B is right 89.9% of the time when the labelled slide is among the four frames, and 67-68% when
  it is not (S2m, R7, S7-lite alike). Better evidence therefore moves accuracy by about a fifth of the evidence
  gain (7.6 points hit@4 -> 1.4 points accuracy). The question set limits what accuracy can show: half the
  generated questions can be answered from the text alone (step 7), and question-only already reaches 49.5. On the
  questions that are not guessable, frames are worth almost 60 points.
- **Remaining work orders.** W21 (human evidence pilot) needs the owner and the supervisor's consent first; not
  started. W22 (freeze R7) follows this commit.

## Step 10 (2026-11-22): freeze (W22)

- `uv run python scripts/v4_upgrade.py freeze` wrote `docs/v4/freeze.json`. Finalist **R7** (closing rule), setting
  zsum with weights 1-1-1, at commit c4d73ea. It records sha256 hashes of the 17 files R7's frames depend on (code,
  settings, cohorts, prompts) and the frame-text engine: RapidOCR 1.4.4 on the CPU, angle classifier off, scale
  1.0, as for every cache so far. No checkpoint: R7 is not trained.
- From here, no change to R7's code, settings or caches. The fresh cohort stays sealed until the joint confirmation
  run with the slide-state branch (FOUNDATION section 6).
- Open: W21, the human evidence pilot (owner; the supervisor's consent first).


## Step 11 (2026-11-22): latency check (owner's question)

- **Question.** Does R7 make answering slower than the finished study's best system (S2m)?
- **How.** Three sources, nothing written to the frozen folders:
  - S2m's own per-question timings, saved in its dev pools (514 questions; the old run).
  - The answer model's time per call, saved in the W20 records on dev2 (`answer_seconds`, `decode_seconds`).
  - A new timing run of R7 on 150 dev2 questions (T1-T3), RTX 5060 Ti. The query embeddings are computed fresh
    (no cache); the lecture index is loaded once per lecture.
- **Per question (mean seconds).**
  | Step | S2m | R7 |
  |---|---|---|
  | choose the 4 frames, decoding included | 1.01 (trained locator 0.34, decoding about 9 candidates 0.52) | 0.10 (scoring 0.02, decoding 4 frames 0.08) |
  | answer, Qwen3-VL-4B | 2.08 | 2.10 |
  | answer, Qwen3-VL-2B | 0.64 | 0.61 |
  Both systems show 4 frames, so the answer model receives the same number of image tokens (878). R7 adds no
  time per question. The two picking times come from different runs, so they say "R7 is not slower", not an
  exact speed-up. (Corrected 2026-11-29: an earlier version said S2m's encoders ran on the CPU; the pool code uses
  the GPU. Same-machine timing: `reports/v5/reworded.md`.)
- **Once per video (new cost).** R7 needs the text on each slide state, read before any question. On three dev2
  lectures (about 5 minutes each, 13-17 states): RapidOCR on the CPU 2.1-3.7 s per video minute, on the GPU
  0.35-0.78 s per video minute. The slide states themselves come from the picture embeddings that S2m also needs.
- **Reading.** R7 does not add answer latency; it shortens the frame choice. Its only extra cost is reading slide
  text once per video, a few seconds per video minute on the CPU.

## Step 12 (2026-11-26): W21 consent, and a three-model review of both branches

- **W21 consent (corrected 2026-11-29).** The owner reports that the supervisor said "we can work like this way".
  That does not say whether ethics review, participant consent or showing the lecture frames is covered. Nothing is
  collected until the owner confirms those points. (The first version of this entry claimed approval of the whole
  plan; that was more than was reported.)
- **Review meeting.** At the owner's request, three models review branch 3 (this upgrade, v4) and branch 4 (the
  slide-state branch, v5) for gaps, novelty and the next steps: Claude (Fable 5.2), Codex (GPT-6.2, extra-high
  reasoning) and Gemini. Each reads the same brief; the builder writes the agreed plan in `docs/v5/`.
- **Round 1 and 2** (`collab/`, local): Fable and Codex agree that branch 3's claim is retrieval, not accuracy; that
  the paper should be an analysis paper with pre-registered negative results plus at most one method bet; drop M4
  and M5 (M5 only if the pilot finds >= 10% two-slide questions); M3 not first; keep R7 frozen as registered; keep
  the representative pilot draw. Gemini gave no answer (free-tier Flash models overloaded all day; Pro has no
  free quota).
- **W21 packets** (`scripts/v4_foundation.py packets --cohort dev2`, code drafted by Codex, reviewed and run here):
  100 questions in hash order, one per lecture first (98 lectures; T1 47, T2 32, T3 13, T4 8), 177 contact sheets
  with 3,260 numbered state frames at native 640x360 (legibility is judged), transcript excerpts, and the automatic
  labels in a separate file. Under `runs/v4/review/dev2/` (not in git). Test added; 22 passed, 1 xfailed.

## Step 13 (2026-11-26): free analyses on dev2 (plan step 1)

`scripts/v4_analysis.py` -> `reports/v4/analysis_dev2.md`. Saved answer records only, no model calls. dev2 is from
here on development data: its misses were inspected.
- **Showing the labelled slide helps, on every type.** Within the same question, over all system pairs and both
  readers where exactly one system shows the slide (1,186 switches): correct +31.5 points (+24.9, +38.2); T1 +36.8,
  **T2 +22.0 (+14.2, +29.7)**, T3 +30.8. So figure hits do convert; the flat T2 accuracy of S2m and R7 (73.2) is
  churn between questions. The naive "accuracy given hit vs given miss" compares different questions and is
  misleading on T2 (R7 +2.4, S2m +11.2).
- **R7's gain is found where question and slide share words** (corrected 2026-11-29; the first title, "R7's whole
  gain comes from word match", claimed a cause that was not tested). hit@4 by the share of question and option words found in the source
  slide's OCR text:
  | overlap | questions | S2m | R7 | R7 - S2m |
  |---|---|---|---|---|
  | none | 139 (T1 49, T2 77, T3 13) | 58.3 | 51.8 | -6.5 |
  | low (0-0.25] | 176 | 79.5 | 90.3 | +10.8 |
  | mid (0.25-0.5] | 132 | 76.5 | 91.7 | +15.2 |
  | high (> 0.5) | 54 | 81.5 | 96.3 | +14.8 |
  On the 28% of questions that share no word with their slide there is no gain: R7 - S2m -6.5 with an interval of
  (-15.0, +2.3), so a loss is not shown either. The other groups gain: +10.8 (+4.2, +17.7), +15.2 (+7.7, +22.9),
  +14.8 (+5.7, +25.5). The ablation (v5 log step 8) shows that word match is not the only cause.
- **OCR glues words.** RapidOCR at 360p often drops the space between words ("makingwaves", "may8"), so word match
  misses words that are on the slide. A word-splitting repair is a candidate v5 setting (R7 stays frozen).
