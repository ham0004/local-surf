# T5 pilot 3: spoken-answer questions written by hand (fixed 2026-12-11, before any question is written)

**Why.** Pilots 1 and 2 (log steps 26-29) used a model generator and kept 7 and 6 of 38 segments; the speech carried the answers
(speech-only right 93% and 92%), but too many questions were guessable from the question alone (80% and 50%). The owner judged the
generation process to be the weak part and asked for the questions to be written by hand. This pilot changes only the writer; the
segment rule, the code filters, the validation and the go rule are those of pilot 2 (docs/v5/T5_pilot2.md).

**Writer.** The builder writes every question after reading the speech, the OCR text and the slide frame of the segment. No answer
model is called while writing. All 38 are written, the file is hashed and committed, and only then is validation run, once.

**Segments.** train2 lectures only, in sha256("v5-t5c:" + lecture) order, skipping every lecture used in pilots 1 and 2; the first 38
that have a segment meeting the pilot-2 rule (not the first segment; 15-90 s; 40-250 speech words; OCR without title, outline,
agenda, acknowledg, thank, disclos, reference, question or contact; at least two sentences of 8 or more words with under 20% of their
content words in the OCR). Per lecture, the first such segment in sha256("v5-t5c:" + lecture + ":" + start) order.

**Writing rules (as the pilot-2 prompt).** One fact the speaker states that is not on the slide and that an expert could not infer: a
number, a name, which of several alternatives, a concrete example or a result specific to this talk; not a general reason or
definition. The stem names the topic in the slide's words and uses no word of the answer. Four options that answer the same question,
equally believable to an expert who did not hear the talk, within 3 words of the key's length, no always/only/every/never, one wrong
option using a term from the slide, none true according to the speech. evidence_speech: the exact words (5-40) stating the fact. If
no such fact exists, the segment is skipped and counts as failed.

**Code filters, validation, go rule.** Unchanged from pilot 2: F1, G1, G2, G3, L, S, A; Qwen3-VL-4B greedy, two option orders; keep
only if speech-only is right in both orders and slide-frame-only and question-only are wrong in both. Go: at least 10 of 38 kept,
question-only accuracy over all filtered questions at most 45%, speech-only at least 80%, and at most 2 of 10 kept questions (hash
order) judged defective. Because the builder wrote them, the defect reading is done by two reviewer models (GPT-6.2 Astra and Gemini
4 Neon; Fable 5.2 if one fails), and a question is defective if either marks it so.

**Caveats to report.** The writer is still a language model, so this tests careful writing, not human writing. Keeping only what
Qwen3-VL-4B gets right with speech inflates later speech gains measured with the same model.

**If the go rule is met:** the full set (150-200 questions on training lectures, then a human check of 50) is planned under new
fixed rules. **If not:** the spoken-answer limitation of step 29 stands.

**Frozen 2026-12-11.** 20 questions written, 18 segments skipped (no spoken fact that is off the slide and hard to guess). File `docs/v5/T5_pilot3_written.jsonl` (copy of `runs/v5/t5c/written.jsonl`), sha256 `270b2c47830ff37dad05f8b9ce70a6fa193aa145020bfd02fb8ed59f258859cd`. Two drafts were changed before freezing after the builder looked at their slide frames (the answer was printed on the slide: 43.5% on a bar chart; a 6,000 axis on a fold-change chart). No answer model was called.
