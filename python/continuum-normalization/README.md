# Continuum ranking worker

English | [中文](README.zh.md)

This package uses the same Python algorithm to generate 2- to 8-gram windows for queries and document text. CJK runs such as Chinese count characters, Latin text counts words, and match spans use UTF-16 offsets into the original text. Each window computes BM25 independently, using statistics from the complete authorized corpus supplied by the caller, then fuses the competition ranks of candidates. Candidates with equal scores share a rank; when a route has only tied scores, only records absent from other routes receive contribution from that route.

The ranking worker handles text sent by the caller over standard input, does not read Sessions, does not authorize candidates, and does not call a model. The legacy `continuum.rank` method accepts `version: 1`, `query`, `corpus`, `candidates`, and `topK`. Corpus items contain `recordId`, `revision`, and `content`; candidates contain only identity and revision. It returns seven route ranks, fused scores, and the reasons records received no rank. If the complete request exceeds the window or frame budget, the worker rejects the ranking instead of re-estimating scores from a truncated corpus.

Hybrid recall uses `continuum.indexDocument` to derive one record's window lengths, postings, and original-text spans; `continuum.rankStored` reads one fixed snapshot of the derived SQLite index named by the caller and returns direct windows, metadata, and optional L1 routes along with unscored and budget evidence; `continuum.fuse` fuses the route results it receives with the same rank rules. These operations use the request's authorized scopes and algorithm version and do not load Session or another corpus into the process.

Source tests are under [tests](tests/). This package requires Python 3.11 or newer and uses the tokenization dependencies declared in [pyproject.toml](pyproject.toml). The ranking worker does not write input text to diagnostics.
