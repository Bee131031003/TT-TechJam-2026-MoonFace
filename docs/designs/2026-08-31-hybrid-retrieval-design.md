# Hybrid Retrieval V1 Design

**Status:** Approved for implementation on 2026-08-31

**Design baseline:** `1ff4c70a9d6d2a7cb250a19ecf7a9eb5c63827f1` (`ranking`)

**Implementation branch:** `search`
**Classification:** Behavioral experiment plus a necessary retrieval/reranker compatibility change

## Objective

Build a deterministic hybrid candidate-generation module for the 50,000-product catalog:

```text
normalized retrieval query
    |-- unchanged SQLite FTS5 BM25 over the whole catalog (Top 50)
    `-- independent whole-catalog dense retrieval (Top 50)
                         |
                  union and deduplicate
                         |
             equal-weight Reciprocal Rank Fusion
                         |
                    fused Top 50
                         |
          small RetrievalResult -> Candidate adapter
                         |
                  existing reranker
```

The first experiment isolates the addition of an independent dense retrieval channel. It does not introduce field weighting, multiple embedding models, FAISS, query rewriting inside retrieval, or an RRF-score contribution in the reranker.

## Governing Rules

The implementation must preserve the requirements in `PROJECT_RULES.md`, especially:

- `DATA-001` through `DATA-004`: no ground truth, scenario type, hidden intent, or fabricated catalog entries at runtime;
- `API-001` through `API-007`: preserve the strict Agent interface and response schema;
- `RET-002` through `RET-005`: consume the normalized active query, preserve retrieval evidence, keep retrieval separate from final ranking, and diagnose candidate generation independently;
- `VEC-002` through `VEC-007`: artifact provenance, compatibility, alignment, and experimental configuration;
- `RANK-002` and `RANK-006`: ranking consumes normalized intent and ranking changes require controlled evidence;
- `EXP-002` through `EXP-004`: separate correctness from effectiveness and record controlled comparisons;
- `TEAM-003`, `TEAM-004`, and `TEAM-010`: keep interfaces small, classify behavior changes honestly, and approve shared-interface changes.

## Goals

1. Allow dense retrieval to recover products absent from the BM25 Top 50.
2. Preserve unchanged BM25 behavior as an independently testable channel.
3. Fuse lexical and dense ranks deterministically without calibrating unlike score scales.
4. Keep retrieval evidence separate from reranker policy.
5. Validate every embedding row's association with its `parent_asin` and catalog version.
6. Run query encoding and whole-matrix similarity locally with a pinned model revision.
7. Measure candidate-generation effectiveness separately from final ranking.

## Non-goals

- Supporting more than one embedding model in V1.
- Assuming `multi-qa-MiniLM-L6-cos-v1` outperforms the previous `all-MiniLM-L6-v2` sketch.
- Comparing embedding models in the initial implementation.
- Adding FAISS or an external vector database.
- Applying dense similarity only to BM25 candidates.
- Changing BM25 tokenization, FTS fields, field weights, or SQL ordering.
- Adding RRF score as a reranker scoring contribution.
- Redesigning the conversation-state implementation.
- Adding a generic contracts or adapter framework.
- Committing generated embeddings or model weights to Git.

## Module and Interface Design

### Retrieval module

`starter/retrieval.py` will contain a deep `HybridRetriever` module. Its external interface is:

```python
HybridRetriever.retrieve(query: str, limit: int = 50) -> list[RetrievalResult]
```

`RetrievalResult` is retrieval-owned evidence and must not depend on `starter.reranker.Candidate`:

```python
@dataclass(frozen=True)
class RetrievalResult:
    parent_asin: str
    retrieval_rank: int
    rrf_score: float
    bm25_rank: int | None
    bm25_score: float | None
    dense_rank: int | None
    dense_score: float | None
```

The retrieval module owns:

- the existing SQLite FTS5 index and BM25 query behavior;
- dense artifact loading and validation;
- runtime query encoding;
- whole-catalog NumPy similarity;
- lexical/dense cutoffs;
- union, deduplication, and RRF ordering;
- deterministic retrieval ranks and diagnostic evidence.

It does not import the reranker's `Candidate`, inspect evaluator-private data, or make final policy/ranking decisions.

### Integration adapter

The Agent remains the integration owner. A small adapter near the Agent orchestration maps each `RetrievalResult` plus its catalog product to `Candidate`:

```text
RetrievalResult + catalog_by_asin[result.parent_asin] -> Candidate
```

The adapter copies lexical and dense ranks/scores and the generic `retrieval_rank`. It does not reinterpret or rescore them. No generic contracts framework is introduced.

The Agent does not persist `RetrievalResult` values as production diagnostic state. Retrieval results flow directly through the adapter into the reranker. Explicit offline diagnostic tooling may capture retrieval output when needed, but the production Agent gains no new persistent diagnostic state for this feature.

### Candidate compatibility field

`Candidate` gains:

```python
retrieval_rank: int | None = None
```

The existing retrieval-rank contribution uses:

```text
candidate.retrieval_rank when present
otherwise candidate.bm25_rank
```

The fallback preserves callers and tests that construct BM25-only candidates. `rrf_score` is not added to `Candidate` as a weighted reranker feature. Existing final-ranking policy remains unchanged except for this necessary compatibility behavior.

### Query ownership

The Agent constructs `RerankIntent` before retrieval and passes `intent.query` to `HybridRetriever`. Both BM25 and dense retrieval receive the exact same query string.

In V1, `intent.query` remains the raw current user message, preserving existing BM25 behavior. Retrieval performs no independent conversation reconstruction or search-only query rewriting. A later conversation/state implementation may improve `intent.query` without changing the retrieval interface.

## Retrieval Configuration

Initial experimental configuration:

```text
bm25_depth = 50
dense_depth = 50
rrf_k = 60
```

The public cutoff is supplied through:

```python
HybridRetriever.retrieve(query, limit=50)
```

`limit` is the single authoritative cutoff for the ordered fused output. With the initial channel depths, the deduplicated union contains at most 100 products, retrieval returns at most 50 fused `RetrievalResult` values, and the reranker receives that returned list without a second input-size cutoff. These values are experimental configuration, not permanent project rules.

### Reciprocal Rank Fusion

For product `p`:

```text
rrf(p) = 1 / (rrf_k + bm25_rank(p))
       + 1 / (rrf_k + dense_rank(p))
```

A missing channel contributes zero. Both channels have equal weight in V1. Results are ordered by:

1. descending RRF score;
2. ascending best available channel rank;
3. ascending `parent_asin`.

The ordered result receives one-based `retrieval_rank`. Use a full stable ordering for the 100-or-fewer union rather than an unstable partial selection.

### Dense-disabled BM25 parity mode

Dense retrieval can be disabled through experimental configuration. In BM25-only mode:

- the unchanged BM25 adapter supplies results;
- `retrieval_rank == bm25_rank` for every result;
- candidate membership and ordering match the committed baseline;
- the reranker's recommendations and ranking diagnostics match the committed baseline for the same inputs.

This parity invariant is a mandatory test and rollback mechanism.

## Dense Model

The initial measured baseline is:

```text
repository: sentence-transformers/multi-qa-MiniLM-L6-cos-v1
dimension: 384
pooling: mean pooling
similarity: dot product over explicitly normalized vectors
artifact dtype: float32
```

The embedding model is configurable and experimental. V1 implements only this model. A comparison with `all-MiniLM-L6-v2` requires a separate controlled experiment after initial diagnostics.

Use `sentence-transformers` rather than duplicating pooling and normalization logic with raw Transformers. The implementation dependency must be pinned in the repository's dependency manifest. Artifact metadata records the actual versions of Python, `sentence-transformers`, `transformers`, PyTorch, and NumPy.

### Query/document encoding semantics

The selected model currently consists of Transformer, mean-pooling, and normalization modules. It defines neither query/document prompts nor a query/document Router. Therefore, `encode_query()`, `encode_document()`, and `encode()` are expected to produce equivalent embeddings for identical text under the pinned runtime.

The implementation will still call `encode_query()` and `encode_document()` to express retrieval intent. A focused test must verify numerical equivalence under the pinned dependency and model revision. No artificial prefixes are permitted unless a future model explicitly defines them and a separate experiment approves them.

### Explicit normalization

Do not trust implicit model behavior alone. The embedding layer must:

1. convert output to `float32`;
2. reject NaN, Inf, and zero-norm vectors;
3. apply explicit L2 normalization;
4. validate resulting norms against a recorded tolerance;
5. record the normalization policy and tolerance in metadata.

The same policy applies to catalog and query embeddings. Dot product is valid only after these checks.

## Canonical Product Text: `product_text_v1`

Every nonempty field is included once, without repetition or score weighting, in this deterministic order:

```text
title: ...
categories: ...
store: ...
details: ...
features: ...
description: ...
```

Rules:

- normalize whitespace;
- omit empty fields;
- sort dictionary keys lexicographically;
- preserve list order;
- flatten nested values deterministically;
- never include `parent_asin`, price, ratings, labels, ground truth, or evaluator-private data;
- use an explicit 512-model-token ceiling;
- never repeat field text to simulate weighting.

The field ordering and 512-token ceiling are experimental representation choices recorded as `product_text_v1`, not permanent project rules.

### Catalog length audit

The real 50,000-product catalog has these combined whitespace-token counts before WordPiece tokenization:

| Statistic | Tokens |
|---|---:|
| Median | 121 |
| P90 | 314 |
| P95 | 401 |
| P99 | 611 |
| Maximum | 2,055 |

16.6% exceed 250 whitespace tokens and 2.0% exceed 512. Actual model-token counts may be higher. The artifact builder must calculate tokenizer-exact counts before encoding and report:

- number and percentage of truncated products;
- token-count percentiles;
- which trailing fields lost content;
- configured model maximum length.

The approved order keeps compact identity and structured fields ahead of long features and descriptions. The final statistics are stored in artifact metadata and the experiment record.

## Artifact Layout

Generated files live under an ignored local directory:

```text
data/embeddings/multi-qa-minilm-l6-cos-v1-v1/
    embeddings.npy
    parent_asins.json
    metadata.json
```

`embeddings.npy` is a C-contiguous `(50000, 384)` `float32` matrix. `parent_asins.json` is an ordered JSON string array with one ID per matrix row. Pickled/object arrays are forbidden.

Products are sorted by `parent_asin` before encoding. The builder verifies exactly 50,000 unique, nonempty catalog IDs and writes IDs and embedding rows together in the same batch loop.

### Required metadata

`metadata.json` records at least:

- artifact schema/version;
- catalog SHA-256 and row count;
- full model repository identifier and resolved immutable revision;
- tokenizer repository identifier and resolved immutable revision;
- embedding dimension and vector count;
- ASIN count;
- `product_text_v1` field order and flattening policy;
- configured tokenizer/model maximum length;
- tokenizer-exact truncation statistics;
- normalization policy and tolerance;
- vector dtype and array order;
- similarity metric;
- RRF-independent artifact build command;
- Python and relevant package versions;
- independent SHA-256 checksums for vector and ASIN files.

Do not add a paired `(parent_asin, row-bytes)` checksum in V1 unless implementation inspection demonstrates a concrete failure that deterministic ordering, same-sequence generation, exact ASIN-order validation, independent file checksums, and focused fake-encoder alignment tests do not catch.

### Runtime validation

Load vectors with `allow_pickle=False`, preferably memory-mapped read-only. Before serving queries, validate:

- metadata schema and artifact version;
- current catalog checksum equals the recorded checksum;
- vector shape, dtype, count, and dimension;
- ASIN count, uniqueness, sorted order, and exact equality with current catalog IDs;
- independent vector and ASIN file checksums;
- no NaN, Inf, or zero vectors;
- every row norm is within the recorded tolerance;
- model/tokenizer identity and revision match the artifact;
- configured text and normalization versions match the artifact;
- dot-product ordering is compatible with normalized vectors.

Any failure produces an actionable initialization error. The hybrid experiment must not silently fall back and then report itself as hybrid.

## Local Model Cache

The matrix does not eliminate the runtime query encoder. Setup must download the pinned model/tokenizer revision into a documented local path under ignored data storage. Runtime loads that exact local revision without silently resolving or downloading a newer revision.

The model repository/revision and tokenizer identity must match artifact metadata. A model-cache mismatch is an initialization error. Model weights and generated artifacts are distributed through reproducible setup/download instructions rather than committed to Git.

## Runtime Dense Search

At query time:

1. reject or return no results for a blank query deterministically;
2. encode the query once;
3. apply explicit `float32` L2 normalization and validation;
4. compute `embeddings @ query_vector` with NumPy;
5. perform a deterministic full ordering using catalog row order and `parent_asin` as tie evidence;
6. retain Dense Top 50 with one-based dense ranks and raw dot-product scores.

Do not add FAISS. Record preprocessing, model-load, query-encoding, matrix-similarity, and total retrieval latency. Reconsider an index only if profiling demonstrates that NumPy is insufficient for the actual evaluation workload.

## Diagnostics and Experiment Design

The initial controlled report uses these exact names:

- **BM25 Candidate Recall@50**
- **Dense Candidate Recall@50**
- **UnionCoverage(BM25@50 ∪ Dense@50)**
- **RRF Candidate Recall@50**

The unordered raw union is not called `Candidate Recall@100` because its size may be less than 100 and it has no single candidate ranking.

Also report:

- official Hit Rate@10, MRR, and MTTC;
- overall and per-scenario results;
- retrieval failure versus downstream ranking failure;
- helpful and harmful target movements;
- rank-10/rank-11 crossings;
- preprocessing duration and peak memory where available;
- startup/model-load latency;
- query-encoding, NumPy-similarity, fusion, and total retrieval latency;
- exact baseline/experiment commits, catalog/evaluator identities, package versions, model revision, and artifact checksums.

Ground truth is used only after retrieval output exists and only inside offline diagnostics.

## Test Strategy

The normal unit suite uses tiny catalog fixtures and a deterministic fake encoder. It must remain fast, deterministic, offline, and independent of real model weights or network access. A separate focused integration/smoke test may load the locally cached pinned model to verify model-specific behavior; it is not part of every normal unit-test run and must never silently download the model.

### Correctness tests

1. `product_text_v1` is deterministic across dictionary insertion orders, preserves list order, omits empty fields, and never repeats fields.
2. The tokenizer audit records exact truncation behavior at the configured 512-token ceiling.
3. Artifact building rejects duplicate/empty ASINs and non-finite or zero vectors.
4. Artifact loading rejects wrong catalog hash, shape, dtype, dimension, count, model/tokenizer revision, text version, normalization policy, independent file checksums, ASIN order, duplicate IDs, NaN, Inf, and zero vectors. Focused fake-encoder tests prove that canonical ASIN IDs, product texts, and vector rows are generated from the same deterministic ordered product sequence.
5. A separate real-model smoke test verifies `encode_query`, `encode_document`, and `encode` numerical equivalence for the pinned model configuration without making the normal unit suite load or download the model.
6. Dense retrieval scores the whole catalog rather than a BM25 subset.
7. RRF handles overlap, single-channel candidates, missing ranks, deduplication, and score/rank ties deterministically.
8. The integration adapter maps retrieval evidence to the correct catalog product and `Candidate` fields.
9. The reranker's retrieval contribution uses `retrieval_rank` and falls back to `bm25_rank`.
10. Official Agent responses remain schema-valid and contain no retrieval diagnostics.

### Mandatory parity test

With dense retrieval disabled, for identical fixtures and queries:

- BM25 ASINs, ranks, and scores match the committed baseline;
- every `retrieval_rank` equals `bm25_rank`;
- the candidate pool passed to the reranker has identical membership and order;
- final recommendations and ranking diagnostics are unchanged.

### Effectiveness tests

Run the unmodified official evaluator and retrieval diagnostics against the same catalog and public set for baseline and hybrid configurations. Model choice, representation, cutoffs, and `rrf_k` remain experimental and cannot be declared successful without Candidate Recall and official-metric evidence.

## Expected Implementation Files

The later implementation plan may introduce or modify only focused files such as:

- `starter/retrieval.py` — `RetrievalResult`, hybrid retrieval, dense loading/search, BM25 adapter, and RRF;
- `starter/agent.py` — orchestration and the small retrieval-to-Candidate adapter;
- `starter/reranker.py` — the `Candidate.retrieval_rank` compatibility field and fallback;
- `scripts/build_dense_artifact.py` — deterministic offline builder;
- `scripts/retrieval_diagnostics.py` — channel/fusion recall reporting;
- focused tests for retrieval, artifacts, integration, parity, and diagnostics;
- a pinned dependency manifest and setup documentation.

Exact file placement may be simplified during planning, but the approved module interfaces and ownership must not change without renewed approval.

## Rollback

The immediate rollback is BM25-only configuration, protected by the mandatory parity invariant. The generated model/artifact files are ignored local assets and can be removed independently of source history. Search implementation commits should remain separable from model-comparison experiments so the hybrid path can be disabled or reverted without changing the existing reranker policy.

## Acceptance Criteria

Implementation is ready for review only when:

1. all baseline and new correctness tests pass;
2. dense-disabled BM25 parity is demonstrated;
3. artifacts pass full compatibility/alignment validation;
4. the query model loads only from the pinned local revision associated with the artifact;
5. NumPy whole-catalog search is profiled before any index is considered;
6. the four approved candidate-generation diagnostics are reported with exact names;
7. the unmodified official evaluator comparison is recorded;
8. no implementation of a second model or FAISS is present;
9. the strict Agent response interface remains valid;
10. no uncommitted ranking-workspace changes were imported implicitly.
