# T5 pilot: questions whose answer is spoken, not written (fixed 2026-12-09, before any call)

Why: every existing question has its answer on the slide, so passing the teacher's speech to the answer model cannot be
measured. T5 asks about something the speaker explains in their own words (a reason, an example, a consequence, a definition
in other words) that the slide does not show. Design from the meetings of 2026-12-06 (GPT-6.2, Fable 5.2, Gemini 4 Neon).

## Source
train2 lectures only (training data; the pilot later serves to choose the speech threshold). Segments from M3AV's annotation
(`seg_speech_ocr.json`), allowed for training lectures. A segment qualifies if it is not the first, lasts at least 8 s and has
at least 40 words of speech. Order: sha256("v5-t5:" + lecture + ":" + start). At most one question per lecture; at most 60
segments tried in total; target 30 kept.

## Generator
The same hosted model as before (Nemotron-3.5-Super-VL-120B, temperature 0), with the slide image, its OCR text and the speech.

```
You write one multiple-choice question for a lecture-video benchmark.

You are given a lecture slide and what the speaker said while it was on screen.

Rules:
- Ask about something the speaker EXPLAINS in speech that is NOT written or drawn on the slide: a reason, an example, a
  consequence, a comparison, or an explanation in the speaker's own words.
- Word the question in your own words. Do not copy phrases of more than four words from the speech.
- The correct option must be a paraphrase of what the speaker says, not a copy, and must not be written on the slide.
- It must not be answerable from general knowledge alone, nor from the slide alone.
- Do not ask about the talk title, authors, affiliations, logos, dates or slide numbers.
- Write exactly 4 options; exactly one is correct; the wrong options must be plausible and of the same kind.
- evidence_speech: copy the exact words of the speech that contain the answer (5-40 words).

OCR text of the slide (may contain recognition errors):
{ocr}

Speech while the slide is shown:
{speech}

Reply with only a JSON object:
{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "evidence_speech": "..."}
```

## Automatic filters (code)
- F1 format: a question, four distinct non-empty options, key in range.
- G1 grounded in speech: at least 80% of the content words of `evidence_speech` occur in the segment's speech.
- G2 not on the slide: fewer than half of the correct option's content words occur in the slide's OCR text.
- G3 paraphrase: fewer than 60% of the question's content words occur in `evidence_speech`.
- Options are put in the fixed hash order of the old protocol.

## Validation by the local answer model (Qwen3-VL-4B, greedy, the project's prompt)
Three answers per question: (a) question only; (b) the slide frame at the segment's middle only; (c) the segment's speech only
(no frame). Keep a question only if (c) is right and (b) is wrong. (a) is recorded and reported (guessable share), not a filter.

## Report (pilot)
Generated, rejected per filter, rejected by validation, kept; the guessable share; 10 kept questions read by the builder and
checked by a second model for meaning. Go/stop for the full set (150-200, on train2 and later the fresh lectures): go if at least
30% of tried segments give a kept question and at most 2 of 10 read questions are defective.
