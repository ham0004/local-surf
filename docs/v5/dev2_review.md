# Full review of the dev2 questions by three reviewer models (fixed 2026-12-11, before any call)

**Why.** The dev2 questions were written by a model (Nemotron-3.5-Super-VL-120B) and filtered by code. Before this step only a
40-question sample was read, by two reviewers (log step 15; GPT-6.2 had no credits). The owner asked for every dev2 question to be
reviewed by the project's three reviewers.

**Reviewers.** Claude Fable 5.2, GPT-6.2 Astra and Gemini 4 Neon, independently; none sees another's answers. Each gets the same
packets: all 530 dev2 questions (T1-T3 501, T4 29) in six batches, with the question, options, the marked key, the type, the OCR text
and the speech of the source slide (and of the partner slide for T4), and the path of the source slide image. A reviewer that can open
images should look at the image for figure questions; otherwise it answers "cannot judge" where the figure decides.

**Per question, one JSON line:**
`{"qa_id": ..., "key": "ok|doubtful|wrong|cannot_judge", "second_right": true|false, "slide_tied": true|false,
"giveaway": true|false, "general_knowledge": true|false, "said_aloud": true|false, "t4_needs_both": true|false|null, "note": "..."}`
- key: is the marked option correct according to the slide and speech shown?
- second_right: is another option also defensible?
- slide_tied: does the question point to one specific slide or moment (not to something on screen all the time, such as a
  webcam, a logo or a running title)?
- giveaway: can the key be picked from the wording of the question and options alone (longest option, only one matching the stem,
  absurd wrong options)?
- general_knowledge: can an expert answer it without the talk?
- said_aloud: for T1/T2, is the answer also said in the speech? (T3 is meant to be linked to speech; answer false for T3.)
- t4_needs_both: for T4 only, are both slides needed?

**Decision rules (per question, majority of the three).**
- A defect counts when at least two reviewers mark it: key doubtful or wrong; second_right; slide_tied false; giveaway;
  general_knowledge; said_aloud (T1/T2); t4_needs_both false. "cannot_judge" is not a vote either way; if fewer than two reviewers
  judge a field, the field is "undecided" for that question.
- A question is **flagged** if it has any majority defect.

**Set-level reading (thresholds of log step 15, unchanged).** Wrong or doubtful key above 10%, or not tied to one slide above 15%,
means the set is not fit as it is for that purpose; T4 is dropped as a group if fewer than 70% need both slides. Rates are reported
overall and by type, with the share undecided.

**Rerun, descriptive.** R7 - S2m hit@4 on dev2 T1-T3 without the flagged questions, with the paired interval over lectures, next to
the step 16 cleaned result. It confirms nothing: dev2 has been inspected.

**Checks on the reviewers.** Before accepting the tally, the builder reads 20 flagged questions (hash order) and records how many
flags hold. Reviewer agreement per field (pairwise percent agreement) is reported. A reviewer that fails to answer a batch after
two tries is reported as missing for that batch; the rule then needs both remaining reviewers to agree.

**Not changed.** No question is edited or deleted from the frozen files; flags are written to `runs/v5/review_dev2/`. The human check
(log steps 17 and 25) stays the check on the labels themselves.
