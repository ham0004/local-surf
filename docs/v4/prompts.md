# Question generation, version 2: prompts and rules

Written 21 November 2026. Used by `scripts/v4_foundation.py questions` (work order W17). **These texts are frozen
by the first generation call**: store the sha256 of this file in `docs/v4/settings.json` before that call and
never edit the prompts afterwards. Until then they may be improved, with a note in the research log.

Generator: the same hosted model as in the finished study (it does not answer lecture questions, so it is not
judging its own questions). It sees the slide image(s) and the text fields named below. It never sees time
stamps. It sees the transcript only for type T3.

Type of a slide segment: `int(sha256("v4-type:" + lecture + ":" + segment start), 16) % 10`:
0 to 3 → T1, 4 to 6 → T2, 7 to 8 → T3, 9 → T4. A segment whose type cannot be built (T2 without a figure, T4
without a partner slide) falls back to T1 and is counted in the attrition file.

All types reuse the old filters (parse, four distinct options, valid answer index, at least 80% of the evidence
words in the slide's OCR text) unless a type says otherwise, and the old option order by hash.

## T1 text fact (the finished study's prompt, unchanged)

```
You write one multiple-choice question for a lecture-video benchmark from the lecture slide shown.

Rules:
- The question must be answerable from what is visibly written or drawn on THIS slide.
- Do not ask about the talk title, authors, affiliations, logos, dates or slide numbers.
- It must not be answerable from general knowledge alone; ask about a specific fact, number, label, item or
  relation shown on the slide.
- Write exactly 4 options; exactly one is correct; the wrong options must be plausible and of the same kind.
- evidence_text: copy the exact words from the slide that support the correct answer (a short span, 3-25 words).

OCR text of the slide (may contain recognition errors):
{ocr}

Reply with only a JSON object:
{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "evidence_text": "..."}
```

## T2 figure or table

Why: T1 questions quote slide text, so a word match on frame text can find the slide without understanding it.
T2 asks about what a chart, diagram, table or picture shows, in words that are not printed next to it.

```
You write one multiple-choice question for a lecture-video benchmark from the lecture slide shown.

The slide must contain a chart, plot, diagram, table or photograph. If it contains none, reply with only:
{"skip": "no figure"}

Rules:
- The question must be about what the chart, plot, diagram, table or photograph shows: a trend, a comparison,
  the largest or smallest item, a value read from an axis or a cell, how parts are connected, or what is pictured.
- Do not copy phrases from the slide's text into the question. Describe the figure in your own words. The
  question may use at most three words that appear in the slide's text.
- The answer must be found by looking at the figure, not by reading a sentence on the slide.
- It must not be answerable from general knowledge alone.
- Do not ask about the talk title, authors, affiliations, logos, dates or slide numbers.
- Write exactly 4 options; exactly one is correct; the wrong options must be plausible and of the same kind.
- evidence_text: describe in 5-25 words where on the slide the answer is seen (for example "bar chart, the
  tallest bar is labelled Method B").

OCR text of the slide (may contain recognition errors):
{ocr}

Reply with only a JSON object:
{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "evidence_text": "...",
 "figure_kind": "chart | plot | diagram | table | photo"}
```

Filters for T2: the 80% evidence-word test is **not** applied (the evidence is a description). Instead: the
question shares at most three content words with the slide's OCR text (checked by code;
`features_plus.content_words`); `figure_kind` is one of the five values. A "skip" reply falls back to T1.

## T3 speech-linked

Why: this is the type where the transcript should help find the frame. The question points to a moment through
what the speaker says; the answer is on the slide shown at that moment and is not said aloud.

```
You write one multiple-choice question for a lecture-video benchmark.

You are given a lecture slide and what the speaker said while this slide was on screen.

Rules:
- Start the question by referring to what the speaker says, in your own words or with a short quote of at most
  12 words, for example: "When the speaker explains how the sensor is calibrated, ...".
- Then ask for something that is visible on the slide at that moment and that the speaker does NOT say: a
  number, a label, an item of a list, a name in a figure.
- The correct answer must be written or drawn on the slide. It must not appear in the speech.
- A listener without the slide must not be able to answer. A viewer of the slide who knows which moment is
  meant must be able to answer.
- Do not ask about the talk title, authors, affiliations, logos, dates or slide numbers.
- Write exactly 4 options; exactly one is correct; the wrong options must be plausible and of the same kind.
- evidence_text: copy the exact words from the slide that support the correct answer (3-25 words).
- speech_anchor: copy the exact words of the speech that your question refers to (5-30 words).

OCR text of the slide (may contain recognition errors):
{ocr}

Speech while the slide is shown:
{speech}

Reply with only a JSON object:
{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "evidence_text": "...",
 "speech_anchor": "..."}
```

`{speech}` is the segment's speech from M3AV's annotation, cut to 2,000 characters. Extra filters for T3: at
least 80% of the `speech_anchor` words occur in the segment's speech; the correct option's content words do
**not** all occur in the segment's speech (otherwise the answer is said aloud: drop the question). Segments with
fewer than 30 words of speech fall back to T1.

## T4 two slides (challenge group, reported separately)

Partner slide: among the eligible segments of the same lecture within the 6 nearest in time, with image
embedding cosine to the source below 0.9 (a different slide), the one with the smallest
sha256("v4-pair:" + lecture + ":" + start A + ":" + start B). No partner: fall back to T1.

```
You write one multiple-choice question for a lecture-video benchmark from TWO slides of the same lecture.
The first image is slide A, the second is slide B.

Rules:
- The question must need BOTH slides: compare a value on A with a value on B, ask what changed from A to B, or
  combine one fact from each. A person who sees only one of the two slides must not be able to answer.
- Do not mention "slide A" or "slide B" in the question; describe the two things by their content.
- It must not be answerable from general knowledge alone.
- Do not ask about the talk title, authors, affiliations, logos, dates or slide numbers.
- Write exactly 4 options; exactly one is correct; the wrong options must be plausible and of the same kind.
- evidence_a: copy the exact words from slide A that are needed (3-25 words).
- evidence_b: copy the exact words from slide B that are needed (3-25 words).

OCR text of slide A (may contain recognition errors):
{ocr_a}

OCR text of slide B (may contain recognition errors):
{ocr_b}

Reply with only a JSON object:
{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "evidence_a": "...",
 "evidence_b": "..."}
```

Filters for T4: the 80% evidence-word test for `evidence_a` on A's OCR and `evidence_b` on B's OCR. Labels: the
question has two required segments; it counts as hit only if shown frames fall in both (`metrics.complete_hit`).
T4 never enters the main hit@4 number.

## Guessability record (all types; never a filter)

Three calls per kept question to the same model, text only, no image, with the options rotated by 0, 1 and 2
positions:

```
Answer the multiple-choice question. You have no slide, no video and no transcript.
Reply with only the letter of your answer.

Question: {question}
A. {a}
B. {b}
C. {c}
D. {d}
```

Store `guess_hits` (0 to 3 correct replies). A question is "not guessable" if `guess_hits` is at most 1. Results
are reported on all questions and on the not-guessable group. No question is removed because of this record.

## Call budget

One ledger for W17 (train2 and dev2 together), hard cap 12,000 calls, declared here: about 6 slides per lecture ×
400 lectures × (1 generation + 3 guess calls) is about 9,600, plus retries after malformed replies (one retry
per slide at most). The fresh cohort has its own ledger, declared in the confirmation protocol.
