"""v4: shared foundation (cohorts, visual states, OCR, simple baselines, metrics) and the upgraded two-path pipeline.

Plan of record: docs/v4/FOUNDATION.md (shared Phase 0) and docs/v4/DIRECTION.md (the upgrade).
SKELETON: functions raise NotImplementedError; each docstring is the specification to implement.
Nothing here may write under runs/m3av, reports/m3av, data/m3av*, docs/v3 or paper/ (frozen study).
"""

RUN = "runs/v4"          # selections, pools, checkpoints of v4
REPORTS = "reports/v4"   # tables and reports of v4
CACHE = "cache/v4"       # states and OCR per lecture (question-independent)
DATA = "data/m3av2"      # new cohorts and questions
K = 4                    # frame budget, fixed
