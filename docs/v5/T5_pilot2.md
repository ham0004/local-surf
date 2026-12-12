# T5 pilot 2: spoken-answer questions, redesigned (fixed 2026-12-09, before any call)

Pilot 1 (log step 26) kept 7 of 38: most questions were guessable from the question alone (20 of the 21 that the slide frame "answered"
were also answered from the question only). Redesign from the meeting of 2026-12-09 (GPT-6.2 and Fable 5.2 agree; Gemini 4 Neon
pending): ask for a specific spoken fact, not a general reason; matched, equally believable wrong options; a skip option; stricter
selection and keep rules.

## Source and selection
train2 lectures only, the next 38 lectures in the pilot's hash order (none used in pilot 1). Per lecture, the first segment in
sha256("v5-t5b:" + lecture + ":" + start) order that: is not the first segment; lasts 15-90 s; has 40-250 words of speech; whose OCR
does not contain title, outline, agenda, acknowledg, thank, disclos, reference, question or contact; and whose speech has at least two
sentences of 8 or more words with under 20% of their content words in the OCR (the speaker adds something).

## Generator (one call per question)
```
You write one multiple-choice question for a lecture-video benchmark from a slide, its OCR text and the speech.
1. Pick ONE fact the speaker states that is not on the slide and that an expert could not infer: a number, a name, which of several alternatives, a concrete example, or a result specific to this talk. Not a general reason or definition. If none, reply {"skip": true}.
2. Question: name the topic in the slide's words; use no word of the answer.
3. Four options: the fact, paraphrased, and three wrong ones that answer the same question, are equally believable to an expert who did not hear the talk, and match its length (within 3 words) and specificity. No always/only/every/never. One wrong option uses a term from the slide. No wrong option may be true according to the speech.
4. evidence_speech: the exact words (5-40) stating the fact.

OCR text of the slide (may contain recognition errors):
{ocr}

Speech while the slide is shown:
{speech}

Reply with only a JSON object:
{"fact": "...", "question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "evidence_speech": "..."}
```

## Code filters
F1 format; G1 at least 80% of evidence words in the speech; G2 under half of the key's content words in the OCR; G3 under 60% of the
question's content words in the evidence; L option lengths within 3 words of the key's; S no content word shared by the question and the
key; A no option contains always, only, every or never. A skip counts as a failed segment.

## Validation (Qwen3-VL-4B, greedy), two option orders (the hash order and its reverse)
Keep only if speech-only is right in both orders, and slide-frame-only and question-only are each wrong in both orders.

## Go rule for the full set
At least 10 of 38 segments kept (26%); question-only accuracy over all filtered questions at most 45%; speech-only at least 80%;
at most 2 of 10 kept questions (hash order) judged defective by the builder and one reviewer model.
Caveat to report: keeping only what this answer model gets right with speech inflates later speech gains measured with the same model.
If the go rule fails, spoken answers are scoped out of this thesis and reported as a limitation.
