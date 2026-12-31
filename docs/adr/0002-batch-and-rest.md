# ADR 0002: batch plus REST

**Status:** accepted

**Decision:** A daily batch job and an online endpoint.

**Alternatives:** Streaming.

**Reason:** Churn does not change by the second.

**Cost we accept:** Scores can be up to a day old.