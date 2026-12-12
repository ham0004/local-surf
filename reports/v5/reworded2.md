# Stricter rewording (dev2, T1-T3)

327 of 501 questions have an accepted rewording by microsoft/Phi-4-mini-instruct (rules: docs/v5/research_log.md step 11); the others are left out. On the accepted ones 60.6% of the unlocked content words are gone on average, at least one option changed in 19.9%, and the mean overlap with the source slide's text goes from 0.194 to 0.162. Robustness check, not a leakage test. hit@4; intervals 95%.

| System | as written | reworded | reworded - as written |
|---|---|---|---|
| S2m | 74.0 | 70.3 | -3.7 (-7.5, +0.3) |
| R7 | 80.1 | 77.4 | -2.8 (-5.0, -0.6) |

| R7 - S2m | all | T1 (172) | T2 (106) | T3 (49) |
|---|---|---|---|---|
| as written | +6.1 (+0.6, +11.6) | +8.7 (+1.2, +16.2) | +5.7 (-4.3, +16.1) | -2.0 (-15.7, +11.1) |
| reworded | +7.0 (+2.1, +12.2) | +7.6 (+1.2, +14.2) | +7.5 (-1.9, +17.5) | +4.1 (-8.3, +16.7) |
