# Shared foundation for the two follow-up studies (v4 and v5)

Written 17 November 2026. Plan of record for the work after the frozen study on branch `framework-2`.
Nothing in this file has been run. Every number marked "v3" comes from the frozen study; every number marked
"target" or "estimate" is a planning figure, not a result.

**Read this file first, on either branch.** Then read the branch's own direction file:

| Branch | What it is | Direction file | Log |
|---|---|---|---|
| `framework-2` | The finished study and its paper. Frozen. Do not change results there. | `docs/v3/` | `docs/v3/research_log.md` |
| `framework-3-upgrade` | Upgrade of the existing two-path pipeline (v4). | `docs/v4/DIRECTION.md` | `docs/v4/research_log.md` |
| `framework-4-states` | A different pipeline: the lecture as a set of slide states (v5). | `docs/v5/DIRECTION.md` | `docs/v5/research_log.md` |

Phase 0 below (data, OCR, baselines, evaluation) is needed by both branches. It is implemented **once, on
`framework-3-upgrade`**, in `src/videoqa/v4/` and `scripts/v4_*.py`. `framework-4-states` takes it with
`git merge framework-3-upgrade` and never edits v4 files itself.

---

## 1. Where the finished study stands (v3, frozen)

Task: a multiple-choice question about a lecture video. A system may show a frozen small answer model at most
**four frames**. The question is which four.

Lecture test (853 generated questions, 112 M3AV lectures, answer model Qwen3-VL-4B). All values are percentages.

| System | What it is | hit@4 | S-src | Answer accuracy |
|---|---|---|---|---|
| S1 | tuned rule pipeline (speech path + picture path + MMR picker) | 74.1 | 68.2 | 82.5 |
| S2m | S1 with Head A (trained speech-to-moment locator) | 79.4 | 73.3 | 87.2 |
| S3 | S1 with Head B (trained frame-set picker) | 73.6 | 68.6 | 82.8 |
| R3 | dense MobileCLIP top frames by question | 64.1 | 60.0 | 78.3 |
| R4 | as R3, scored per answer option | 76.9 | 72.2 | 84.8 |
| R5 | training-free fusion of subtitle and visual scores (VSI-inspired) | 79.8 | 74.8 | 86.5 |
| Question only | no frames, no transcript | n/a | n/a | 51.2 |
| Transcript only | no frames, up to 600 transcript words | n/a | n/a | 62.1 |

What these numbers say, in plain words:

1. **The trained parts did not pay.** Head A's package beats S1 (+5.3 hit@4, confirmed) but not R5 (−0.5, interval
   −3.8 to +2.9). Head B adds nothing confirmed. Removing Head A's learned residual changed nothing confirmed.
2. **Where the labelled slide is lost (S2m, post hoc):** in 11.0% of questions no candidate frame is in the
   labelled interval (candidate miss), and in another 9.6% a candidate is there but the picker drops it (selection
   miss). With a perfect picker on the same candidates, hit@4 would be 89.0.
3. **When a chosen frame is in the interval, the answer is right 93.9% of the time; otherwise 56 to 66%.** This is
   an association, not a causal estimate, but it says the reader is rarely the bottleneck when the slide is shown.
4. **Things never tried:** reading the text on the frames (OCR) in any selector; treating a slide that stays on
   screen as one unit; training the picker on lecture data; a second answer model on lectures; human-checked
   evidence labels.
5. **Weak points a journal reviewer will raise:** the questions are generated from the slide's own text, so a
   word-match on frame text may solve them; the interval labels are automatic and contain false repeats (158 of
   853 questions have a repeat); half the questions are answerable without video; the human check was weak; one
   dataset family.

Point 4 and point 5 meet: **an OCR word-match baseline was never run, and it may be the strongest system.** It is
the first thing to measure (task F7). Both follow-up branches must beat it, not avoid it.

## 2. Rules that are never broken

1. **GPU.** One GPU job at a time. Never start anything that loads CUDA while another job holds the GPU. Stages
   marked CPU below must call `videoqa.v4.guard.force_cpu()` first, which hides the GPU from the process.
2. **Frozen study.** Do not edit, regenerate or delete anything under `runs/m3av`, `reports/m3av`, `data/m3av`,
   `data/m3av_dev`, `data/m3av_test`, `docs/v3`, `paper/`. Read them freely. New outputs go to `runs/v4`,
   `reports/v4`, `data/m3av2`, `cache/v4` (and `v5` for the other branch).
3. **The old test set is spent.** `data/m3av_test` (853 questions) may be used for descriptive continuity numbers
   after a method is frozen. It may never choose a method or a setting.
4. **The fresh test is opened once.** The new held-out lectures (task F1, cohort `fresh`) stay untouched until
   both branches have frozen their finalists, or one branch is formally closed. Then one protocol, one run, one
   report (section 6). No peeking, no partial runs, no "just a sanity check" on fresh lectures.
5. **No dataset annotations at inference on dev or fresh lectures.** M3AV's `ocr/` folder (slide segments, slide
   images, slide OCR) built the questions and labels. A system may read the raw video and the shipped transcript
   only. Using `ocr/` on dev or fresh lectures is label leakage. On **train** lectures it may be used for training
   labels and for checking our own segmentation and OCR.
6. **Equal effort for baselines.** Every baseline gets the same number of development settings as the method it is
   compared with (at most 12 each), and the best development setting is kept. Never weaken a baseline.
7. **Same inputs within a comparison.** Same questions, answer model, prompt, frame count (at most 4), frame size
   (640 px cap), transcript text (none, unless a comparison is about text). Report search work (frames decoded,
   OCR calls) for every system.
8. **Words.** An interval that contains zero is "no confirmed difference", never "equal". Automatic interval hits
   are "labelled-interval hits", never "the slide was visible". A package comparison is not a component effect.
9. **Document every step.** After each task, add a dated step to the branch's `research_log.md` (what was done,
   command, output path, result table with dev/test labelled, decision). Define every new term in plain words.
10. **Git.** Work only on your branch. Commit small. No authorship or tool lines in commit messages. Do not push
    unless the owner says so. Never commit keys, tokens, reviewer names or raw human answers.
11. **Spending and accounts.** No paid services, no new accounts or credentials without the owner.
12. **When a result surprises you, stop and write it down before changing anything.** Do not tune until it looks
    good. If a gate fails, follow the gate's "if it fails" line.

## 3. Glossary

- **Frame budget (K):** the most frames the answer model may see. K = 4 everywhere.
- **Candidate:** a frame a pipeline considered before its final choice.
- **Picker:** the rule or model that chooses the final frames from the candidates.
- **Labelled interval / visible span:** a time span in which the question's source slide is inferred, automatically,
  to be on screen (filter F4 of the old study).
- **hit@4:** 1 if a shown frame's timestamp lies within 1 s of a labelled interval of the source slide or a valid
  repeat. **S-src:** the same, counting only the source segment's own interval (stricter, fewer false repeats).
- **Visual state (state):** a stretch of video during which the picture does not change in content: one slide
  build as shown. New in v4. A slide revealed in three steps gives three states.
- **Slide identity:** states that show the same slide (for example when the speaker returns to it).
- **Build chain:** consecutive states where each adds content to the previous one.
- **State document:** what we store about a state: time span, a representative frame, its on-screen text (OCR),
  the speech said while it is shown, and its image embedding.
- **OCR:** reading the text on a frame. Here RapidOCR on the CPU.
- **BM25:** a standard word-match ranking score (`videoqa.retrieval.bm25_scores`).
- **z(x):** a score standardised within one lecture: (x − mean) / standard deviation.
- **Verified evidence:** a state that human reviewers marked as showing what the question needs, legibly.
- **dev2 / train2 / fresh:** the new development, extra training and held-out cohorts of task F1.
- **Gate:** a decision point with a rule written before the result is seen.

## 4. Phase 0 tasks

Each task lists: goal, inputs, outputs, method, hardware, the check that says it is done, and pitfalls. Skeleton
code exists for each (functions raise `NotImplementedError`; the docstrings hold the exact specification).

### F0. Environment (CPU, 10 minutes)

- Add the OCR dependency: `uv add --optional models rapidocr-onnxruntime`. It must use the **CPU** provider. If
  `onnxruntime-gpu` gets installed, remove it: OCR must never touch the GPU.
- Run `uv run pytest tests/test_v4_foundation.py -q`. The tests are marked "expected to fail" while the skeleton is
  empty; each one turns green when its function is implemented. Remove the mark as you implement.
- Done when: imports work and the guard test passes (`force_cpu()` leaves `torch.cuda.is_available()` false).

### F1. New cohorts from unused M3AV lectures (CPU, 1 hour)

- **Fact (checked 17 Nov 2026):** M3AV's official split has 901 train, 99 dev and 113 test lectures. The old
  study used 300 of the 901 train lectures (297 kept questions), 98 dev and 113 test. **601 official-train
  lectures were never touched.**
- Goal: split those 601 by a fixed hash, before looking at any of them.
- Method (`videoqa.v4.cohorts`): key = sha256("m3av2:" + lecture id). Stratify by source (the id prefix: CHI,
  NIH, Ubi, IPP, MLS). Within each source, order by key and assign in the ratio fresh 200 : dev2 100 : train2 301.
- Output: `data/m3av2/cohorts.json` with the lecture lists and the hash of the file. Commit it. Never change it.
- Known limit: the official split keeps speakers apart only between official train, dev and test. Fresh lectures
  may share a speaker with a training lecture. First look for speaker information in M3AV's files
  (`paper_link.json`, the raw metadata); if speakers can be identified, move every fresh lecture whose speaker is
  in a training cohort to train2 **before** generating questions, and record the rule. If they cannot, state the
  limit in every report and report results by source.
- Done when: the three lists are disjoint from each other and from all old cohorts; counts per source are logged.
- Pitfall: do not open videos, slides or transcripts of fresh lectures in this step.

### F2. Videos for the new cohorts (network and disk, no GPU; hours)

- Reuse the old download and check path (`scripts/m3av_video_check.py`, the same 360p stream choice).
- About 600 lectures at roughly 15 MB each is about 9 GB (estimate; 150 GB were free on D: on 17 Nov).
- Some videos will be gone. Record every missing lecture in `data/m3av2/attrition_videos.json`. A missing fresh
  video is dropped; it is not replaced.
- Done when: every cohort lecture is either present with a passing check or listed as missing.

### F3. Visual states (CPU for the method; one short GPU job for features)

- Needs the dense picture features (one MobileCLIP-S2 embedding every 2 s; `scripts/v3_features.py`). They exist
  for old dev and test lectures. For train, train2, dev2 and fresh lectures they must be computed: a GPU job of
  about 10 s per lecture (estimate from v3: 955 s for 112 lectures). Queue it for when the GPU is free. Until
  then, develop on old dev lectures.
- Method (`videoqa.v4.states`), per lecture, question-independent:
  1. Change score between neighbouring grid frames: 1 − cosine similarity of their embeddings.
  2. A boundary where the change score exceeds `tau_b`. Runs shorter than 4 s are transitions and join the next
     state.
  3. Optional refinement: decode frames between the two grid points and place the boundary within 0.5 s using a
     perceptual hash.
  4. Representative frame of a state: the last grid frame at least 2 s before the state ends (the most complete
     view of a slide that builds up). Also keep the middle frame.
  5. After OCR (F4): link states with the same content into one slide identity (embedding cosine and OCR word
     overlap both high), mark build chains (the earlier state's words are contained in the later one), and mark
     states with fewer than 8 OCR words as "other" (speaker, demo, video clip).
- Choosing `tau_b`: on **train** lectures only, compare boundaries with M3AV's annotated slide segments (allowed on
  train, rule 5). Maximise F1 at a 2 s tolerance. Target (estimate): F1 at least 0.85. Report precision and recall.
- Output: `cache/v4/states/<lecture>.json` (schema in `videoqa.v4.states.State`).
- Done when: the validation report `reports/v4/states_validation.md` exists and the threshold is frozen in
  `docs/v4/settings.json`.
- Pitfalls: picture-in-picture speakers move all the time (the embedding barely changes; fine); animations and
  embedded video make many short states (the 4 s rule merges them); a camera-only lecture has one long "other"
  state. Report how many lectures have fewer than 5 slide states.

### F4. Text on frames (CPU; about a day for all cohorts, estimate)

- OCR only the representative and middle frame of each state, not every grid frame (about 100 times fewer calls).
- Method (`videoqa.v4.ocr_cache`): decode at the video's own size, upscale by `ocr_scale` (try 1.0, 1.5, 2.0),
  RapidOCR, keep words with boxes and confidences.
- Choosing `ocr_scale`: on train lectures, compare our words with M3AV's slide OCR words (recall of distinct
  words). Keep the best; record the recall. This is a free quality check.
- Output: `cache/v4/ocr/<lecture>.json`.
- Done when: every state in every cohort has an OCR record (possibly empty) and the quality report exists.

### F5. Questions, version 2 (hosted API, no GPU; rate-limited)

The old generator prompt asks for a fact written on the slide. That favours word-matching. Version 2 keeps that
type and adds others, so that results can be reported by type.

- Reuse `scripts/m3av_questions.py` (same model, same grounding filters, same hash ordering of options).
- Question types, one per eligible slide, chosen by hash so types are balanced:
  - **T1 text fact** (as before);
  - **T2 figure or table**: the answer must be read from a chart, diagram, table cell or picture, and the question
    must not quote the slide's text;
  - **T3 speech-linked**: the question quotes or paraphrases what the speaker says (the generator now also sees
    the speech of that segment) and asks about what is shown at that moment. This is the type where a transcript
    should help find the frame;
  - **T4 two slides** (only where two different slides are needed, for example before and after): small, reported
    as a separate challenge group, never mixed into the main number.
- Guessability: ask a text-only model (the generator model, question and options only, three option orders) and
  record whether it finds the key. **Do not filter by it.** Report results on all questions and on the
  "not guessable" group. The rule is fixed here, before any question exists.
- Repeat rule, version 2: a segment is a valid repeat only if the word test of the old rule passes **and** the
  slide images are near-duplicates (embedding cosine at least 0.9, tune on old dev review notes). This targets the
  false repeats found in the old review.
- Order of generation: train2 and dev2 first. **Fresh questions are generated only after the methods freeze**, as
  in the old study.
- Output: `data/m3av2/questions_<cohort>.jsonl`, `attrition_<cohort>.json`.
- Budget: the old run tried about 4 to 11 slides per lecture. Plan 6 per lecture: about 1,800 train2, 600 dev2 and
  1,200 fresh questions before filtering (estimate). Keep a call ledger with a hard cap, declared before the run,
  and one ledger for the whole task.

### F6. Labels (CPU)

- Run the old visibility filter (F4 of v3, `scripts/m3av_visibility.py`) unchanged for continuity.
- New label: **source state.** Map each question's source segment to our states (the states that overlap its
  visible span by at least 2 s). `state_hit@4` = 1 if a shown frame lies in a source state or in a state of the
  same slide identity. This is the label the new methods train on (train, train2) and one of the reported measures.
- Output: fields `source_states`, `identity_states` added to the question files of train, train2, dev2 (and old
  dev). For fresh: after the freeze.

### F7. Missing baselines (CPU for R6 to R8; GPU for R9 and for re-running the old systems)

All are training-free. All show the representative frames of the chosen states, at most 4, to the same answer
model with the same prompt. Each gets at most 12 development settings.

| Name | Rule | Settings to try on dev |
|---|---|---|
| R6 OCR word match | BM25 between the question (with options) and each state's OCR words; top 4 different slide identities; fill with R4's order if fewer than 4 have a positive score | query: question / question + options / best over question + option k; BM25 b |
| R7 simple fusion | z(R6 score) · wo + z(speech score of the state) · ws + z(visual score of the state) · wv | weights on a small grid; speech score: R5's text score at the state's times (maximum) |
| R8 dense text | embedding similarity (bge-small, CPU) between the question with options and the state's text (OCR plus the speech said during the state) | text fields: OCR / speech / both |
| R9 page retriever (optional) | a small late-interaction document retriever (ColPali family) on the representative frames | model choice only; skip if it does not fit in 16 GB |

Also re-run on dev2, unchanged: R4, R5, S1, S2m (GPU, when free), so every system is measured on the same new
questions.

- Output: `runs/v4/baselines/<name>/<cohort>.json` ({question id: [frame times]}) and `reports/v4/baselines_dev.md`.
- **R7 is meant to be strong. It is the bar for both branches.**

### F8. Evaluation harness (CPU, plus the answer model on GPU)

- `videoqa.v4.metrics`: hit@4, S-src, state_hit@4, frames shown, search work, and on the human-labelled subset
  verified-evidence hit@4. Paired differences with the old bootstrap (whole lectures resampled, 10,000 draws,
  question-weighted) and Holm for declared families; reuse `scripts/m3av_hits.py:paired` and `holm`.
- Answer accuracy: `scripts/m3av_qa.py` logic with two frozen answer models, run one after the other: Qwen3-VL-4B
  and one model from a different family that fits in 16 GB (check what is current and licensed; decide by a load
  test on dev; record the choice before any fresh answer). Keep both controls (question only, transcript only).
- Memory: record allocated and reserved GPU memory and shared-memory use for every answer run from the start, and
  cap the allocator as in step 97 of the old log. The old out-of-memory deviation must not happen again.
- Report template: one table per cohort, development and test never in the same table, every row with the number
  of questions and lectures.

### F9. Human evidence labels (owner and reviewers; plan before collecting)

The old human check could not reject anything and had no enforced independence. This one fixes that.

- Before collecting: ask the supervisor what the university requires (consent wording, ethics review). Write the
  answer into the log. Do not collect before this.
- Tool: each reviewer has an own login with write access; the server stores the time of every answer; reviewers
  cannot see each other's answers. Two reviewers per question; a third decides disagreements.
- What a reviewer sees: the question, options and key; a numbered contact sheet of the lecture's states
  (representative frames). No system output.
- What a reviewer marks: (a) every state where the needed information is legible; (b) whether more than one state
  is needed; (c) key right, exactly one right option; (d) then, shown the transcript excerpt only: answerable
  without the picture?
- Size: 100 dev2 questions first (pilot, about 5 hours of reviewer time in total, estimate). The pilot gives two
  numbers that steer everything: how often the automatic label agrees with humans, and how often more than one
  state is needed. Then 300 fresh questions after the freeze.
- Output: pseudonymous votes only (`reports/v4/human_evidence_<cohort>.json`); names and raw answers stay out of
  git.

### Gate G0 (after F7 on dev2 and old dev)

Write the table of all baselines and old systems first, then read it against these rules:

| Outcome on dev (labelled-interval hit@4 and state_hit@4) | Decision |
|---|---|
| R6 or R7 beats S2m and R5 by 3 points or more | Expected case. OCR and states are the main lever. Both branches go ahead; every later method must beat R7. |
| R6 and R7 are within 3 points of R5 | Word match is not the lever. Branch v4 goes ahead with pickers; branch v5 must show its gain comes from alignment, not OCR. |
| R7 reaches 93% or more state_hit@4 | Selection is nearly solved on these questions. Stop method work on T1 questions; the paper becomes "simple fusion is enough, and here is what current selectors miss", and method work continues only on T2 to T4 questions. |
| Humans disagree with the automatic label on more than 15% of the pilot | Fix labels (F5 repeat rule, F6) before any method work. |

## 5. Statistics, fixed now

- Unit of resampling: the lecture. Estimand: question-weighted paired difference in percentage points.
- Intervals: 95% percentile, 10,000 resamples, unadjusted. Holm on the p-values of the declared family only.
- Planning size (estimate, not a power analysis): to detect a 3-point paired difference with about 15% discordant
  questions needs roughly 1,300 questions; 5 points needs roughly 470. So the fresh test should have at least
  1,200 questions on about 200 lectures, and the human-labelled subset (300) supports the label, not the headline.
- A failed answer counts as wrong. A failed control answer is unknown. Nothing is retried. Decide this in code
  before the run.

## 6. The single confirmation run (after both branches freeze)

1. Each branch writes `docs/v<N>/freeze.json`: code commit, settings, checkpoint hashes, the one finalist system.
2. One protocol file `docs/v4/confirmation_protocol.md`, written before fresh questions are generated, declares:
   - primary measure: labelled-interval hit@4 on all fresh questions (S-src version as sensitivity; state_hit@4
     and verified-evidence hit@4 as secondary);
   - family: finalist(v4) − best baseline, finalist(v5) − best baseline, finalist(v5) − finalist(v4), where "best
     baseline" is the one baseline chosen on dev2;
   - secondary: answer accuracy with two answer models, by question type, by "not guessable" group, by source;
   - all rules of section 5.
3. Generate fresh questions, build labels, run every system once, report once.
4. If a branch was closed earlier, its contrast is dropped from the family before the run, in writing.

## 7. What kind of paper each outcome supports

The owner wants a Q1 journal. Journals have no fixed deadline, which fits a study of about three months. Check
each journal's current quartile (JCR or SJR) and scope at submission time; the list is a starting point, not a
verified ranking.

| Outcome | Paper | Journals to consider |
|---|---|---|
| A method beats R7 and R5 on the fresh test, on two answer models, with human-checked evidence | method paper with a new benchmark protocol | IEEE Transactions on Multimedia; Pattern Recognition; Knowledge-Based Systems; Information Processing and Management |
| No method beats R7, but the baselines, labels and analysis are solid | empirical and benchmark paper: "what a four-frame budget needs in lectures" | Expert Systems with Applications; IEEE Transactions on Learning Technologies; Computers and Education: Artificial Intelligence |
| Gains only on one question type or one answer model | scoped method paper, the same journals as row 2 | as row 2 |

For any of them the paper needs: fresh held-out data, the strong simple baselines, two answer models, human-checked
evidence on a sample, component ablations with matched budgets, cost, and at least one transfer test outside M3AV
(candidates: LPM, Video-MMLU, LEMON; check licences and what labels exist before choosing; answer accuracy with
controls is enough there).

## 8. Closest earlier work (so nothing is overclaimed)

Checked by search on 17 November 2026 in addition to the auditor's list of 11 November. Read each paper before
citing it; this table is a map, not a review.

| Work | What it already does | What we may not claim |
|---|---|---|
| VSI (arXiv 2508.06869) | subtitle plus visual retrieval for key frames | combining speech and pictures |
| Video-RAG (arXiv 2411.13093, NeurIPS 2025) | OCR, speech and detector text retrieved as extra input for a video model | using OCR and speech text as retrieval aids |
| PreMind (arXiv 2503.00162) | splits presentation videos into one segment per slide with a VLM and builds a text index per segment | slide-level indexing of lectures |
| Video-RAC (2025) | slide-transition detection with CLIP and SSIM to chunk lectures for retrieval | detecting slide changes to build retrieval units |
| COSER (arXiv 2504.19406) | key-frame slides aligned to transcript by time | pairing slides and speech by time |
| MaViLS (Interspeech 2024); Tsuchiya and Minamiguchi (2017) | align speech to slides or slide parts | speech-to-slide alignment as such |
| CourseTimeQA (arXiv 2512.00360) | timestamped lecture QA under a single-GPU budget | lecture QA under a small-hardware budget |
| Frame-Voyager, HFS, ReaSon, GCR, ReQuest | learned or set-level frame selection | learned or set-level selection as such |
| ColPali; SlideVQA; Chain of Evidence | page retrieval and multi-slide evidence | document-style retrieval of slides |

What is left to claim must be narrow and shown by ablation: a selection rule for a strict frame budget that uses
states, text on frames and speech together; evidence that it beats the simple fusion R7; and an evaluation with
human-checked evidence on fresh lectures.

## 9. Hardware plan (estimates)

| Work | Hardware | Time |
|---|---|---|
| F1, F3 method, F4, F6, R6 to R8, all analysis | CPU | hours to one day |
| Dense features for about 900 new lectures | GPU, one job | about 2.5 hours |
| Re-running S1, S2m, R4, R5 on dev2 | GPU | about 1 hour |
| Answer accuracy, two models, about 600 dev2 questions, about 10 systems | GPU | about 8 to 10 hours |
| Training pickers or rankers on cached features | CPU or a few GPU minutes | minutes |

Everything on the CPU list can be done while the GPU is busy with another project.
