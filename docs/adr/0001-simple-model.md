# ADR 0001: the simplest model near the best

**Status:** accepted

**Decision:** Pick the simplest candidate within 0.01 PR-AUC of the best.

**Alternatives:** Always the best score; deep learning.

**Reason:** Small tabular data; easier to explain and run.

**Cost we accept:** Possibly a tiny amount of accuracy.