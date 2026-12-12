# Ablation of S6 on dev (W12; development, descriptive)

S6's kept setting: `rep_top_1-0.5-1`; frame text with fuzzy match: False. 514 questions.

| Variant | hit@4 | S-src | state_hit@4 | hit@4 vs full S6 (95% interval) |
|---|---|---|---|---|
| full S6 | 81.3 | 76.5 | 85.4 | - |
| without picture | 80.2 | 74.9 | 83.7 | -1.2 (-2.3, -0.2) |
| without speech | 80.5 | 75.7 | 84.6 | -0.8 (-1.6, -0.2) |
| without frame text | 80.0 | 74.9 | 83.9 | -1.4 (-2.7, -0.2) |
| fuzzy match switched on | 80.7 | 75.9 | 84.8 | -0.6 (-1.3, +0.0) |
| S2m's own MMR picker (reference) | 77.0 | 71.6 | 80.0 | -4.3 (-8.1, -0.4) |
| without one-frame-per-slide | 78.6 | 74.1 | 82.3 | -2.7 (-4.5, -1.2) |
