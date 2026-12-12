# Reproduction of the frozen systems on old dev (work order W04)

Recomputed chosen frames (S1, S2m: the frozen `select(pool, "mmropt", 4, qo_emb)`; R4, R5: their pools) against the saved per-question hits in `reports/m3av/hits_dev.json`.

| System | Questions | hit@4 agree | S-src agree | saved hit@4 | saved S-src |
|---|---|---|---|---|---|
| S1 | 514 | 514 | 514 | 70.2 | 64.6 |
| S2m | 514 | 514 | 514 | 77.0 | 71.6 |
| R4 | 514 | 514 | 514 | 75.1 | 70.4 |
| R5 | 514 | 514 | 514 | 76.1 | 71.6 |

Disagreeing questions: none.
