# OCR quality against M3AV's slide OCR (train lectures, W07)

Scale fixed at 1.0: RapidOCR's detector rescales every 360p frame so that its shorter side is 736 px, so an upscale changes only the crops the recogniser reads; the planned three-scale comparison did not fit the machine's memory and time (research log step 6).

20 train lectures. For each annotated segment, the state shown 1 s before the segment ends (when M3AV saved its slide image) is read at the given upscale with RapidOCR (CPU); recall = share of the segment's distinct OCR words (M3AV, PaddleOCR on the original slide image) that we also read, micro over segments.

| scale | word recall | reference words |
|---|---|---|
| 1.0 | 0.461 | 15395 |

Chosen scale = 1.0 (recall 0.461).
