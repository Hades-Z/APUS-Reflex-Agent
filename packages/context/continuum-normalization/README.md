---
kind: package-reference
description: "Rank Continuum's independent L1 candidates with a managed local Python worker."
---

# Continuum normalization

English | [中文](README.zh.md)

## Summary

Mount this provider to add an independent L1 classification route to Continuum without changing its legacy lexical retrieval. The provider runs the [Python ranking worker](../../../python/continuum-normalization/README.md) locally. The worker receives only the active corpus allowed by the current read; it does not call a model.

## Table of Contents

- [Configuration](#configuration)
- [Model Experience](#model-experience)
- [Known Limitations and Deferred Work](#known-limitations-and-deferred-work)
- [Dev Note](#dev-note)

<a id="configuration"></a>
## Configuration

Mount `@deepseek-ai/dsh-continuum-normalization` in a profile with a local `subprocess` provider, Continuum, and a taxonomy-aware Jev selector. `python` names a deployment-controlled executable with `dsh-continuum-normalization` installed. One worker serves the profile; cancellation or a broken protocol stops the process, and a later request can start a fresh one. The provider does not log the corpus.

| Configuration | Default | Purpose |
| --- | --- | --- |
| `python` | `python3` | Interpreter that loads the installed worker. |
| `maxFrameBytes` | `4194304` | Maximum bytes in each complete protocol frame. |
| `maxGrams` | `250000` | Total windows allowed across one query and its corpus. |
| `timeoutMs` | `3000` | Time to start the worker and settle one request. |
| `untaggedLimit` | `2` | Maximum compensation candidates without comparable tags; `0` disables compensation. |

<a id="model-experience"></a>
## Model Experience

### L1 candidate ranking

#### What the model sees

The main model receives only the final source-backed recall. Jev sees the category questions and the bounded relevance excerpts; the Python worker does not supply model instructions.

#### Token effect

The enabled route adds a category judgement even below the large-pool threshold. The large-pool category filter then uses the deduplicated count, including in `rank` mode. The bounded excerpt uses the original text around a contributing window; the original context budget still applies.

#### KV Cache effect

Mounting the provider adds no text to the system prompt. The per-query recall can change with the selected source records.

## Known Limitations and Deferred Work

<a id="known-limitations-and-deferred-work"></a>

- The provider accepts one request at a time. A busy worker, timeout, or corpus beyond the configured bounds leaves the independent route unavailable. The provider does not truncate the corpus or substitute another tokenizer. It needs no invariant companion because the caller owns candidate membership and the process owns its protocol state.

<a id="dev-note"></a>
### Dev Note

None.
