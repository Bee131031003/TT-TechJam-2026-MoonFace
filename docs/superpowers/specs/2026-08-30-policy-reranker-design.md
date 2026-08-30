# Policy Reranker Design

## Purpose

Extend the existing pointwise product scorer with a listwise policy reranker. The scorer continues to estimate how relevant each candidate is in isolation. The policy reranker may then reorder near-tied candidates when the runtime intent warrants it, while protecting relevance and reliable hard constraints.

The implementation is owned by Person 3 and is confined to:

- `starter/reranker.py`
- `tests/test_reranker.py`

It must not modify or depend on Person 1 parsing logic, Person 2 retrieval logic, shared contracts, the evaluator, or datasets.

## Runtime Modes

The only production runtime modes are:

- `buying`: preserve base relevance order, except that a reliable hard-constraint guard may resolve near ties.
- `browsing`: apply protected, banded Maximal Marginal Relevance (MMR), subject to the same guard.
- `uncertain`: preserve base relevance order without diversity.

Any unknown mode is normalized to `uncertain`. `boundary` is an evaluator scenario label, not a production runtime mode, and must never appear in policy logic.

## Inputs and Compatibility

The reranker consumes only normalized `RerankIntent`, `ScoredCandidate` objects, `ScoringConfig`, and a new `PolicyConfig`. It does not parse conversation text to discover hard constraints. Temporary `intent_from_message` behavior remains an adapter for existing tests and is not a dependency of policy scoring.

`PolicyConfig` is a separate frozen dataclass with these V1 defaults:

| Setting | Default |
|---|---:|
| `browsing_relevance_weight` | `0.90` |
| `browsing_redundancy_weight` | `0.10` |
| `protected_prefix` | `3` |
| `rerank_pool_size` | `20` |
| `near_tie_threshold` | `0.05` |
| `top10_boundary` | `10` |
| `top10_min_redundancy_gain` | `0.10` |
| `title_similarity_weight` | `0.40` |
| `category_similarity_weight` | `0.30` |
| `feature_similarity_weight` | `0.20` |
| `store_similarity_weight` | `0.10` |

`rerank` and `rank_candidates` accept an optional `PolicyConfig`, preserving all existing call sites.

`RankedCandidate.final_score` stays in place because it is part of an existing shared data shape. It is always set to `base_relevance_score`, is never used to sort the policy result, and is explicitly non-authoritative. `final_rank` is the authoritative output.

## Reliable Hard-Constraint Guard

Only normalized entries in `RerankIntent.requirements` are authoritative hard constraints in V1. Query text, `positive_terms`, and values inferred by the temporary parser do not become hard constraints. This convention lets Person 1 supply reliable structured state later without creating a parser dependency in Person 3 code.

Each requirement key maps to one or more acceptable normalized values. Values for the same key are alternatives; different keys are cumulative requirements. Candidate metadata is normalized into tokens from title, categories, features, details, description, and store. A requirement is satisfied when all tokens of at least one acceptable value are present in that metadata. Otherwise it contributes one violation.

The guard compares violation counts rather than filtering products from the result:

- Diversity must never promote a candidate with more known violations over a comparable candidate with fewer violations.
- Buying mode forms the same near-tie relevance bands used by browsing, orders lower-violation candidates first only within each band, and retains stable base relevance order within the same violation count. It never moves candidates across relevance bands.
- Browsing mode partitions each relevance band by violation count before applying MMR, so MMR cannot cross a constraint-quality partition.
- Uncertain mode remains pure relevance order in V1.

Budget and exclusions remain pointwise scorer signals until their source can be explicitly guaranteed as reliable structured state. The policy layer must not guess source reliability.

## Browsing Policy

### Base ordering and normalization

Candidates first receive the existing deterministic base order: descending `base_relevance_score`, then retrieval tie ranks, then `parent_asin`.

For the reranking pool only, finite base relevance is min-max normalized to `[0, 1]`. A non-finite score normalizes to `0.0`. If every finite score is equal, every finite normalized relevance value is `1.0`. Candidates after `rerank_pool_size` retain their base order.

### Protected prefix and relevance bands

The first `protected_prefix` candidates are copied unchanged into the final list and participate in later redundancy calculations.

The remainder of the reranking pool is divided greedily in base order. A band begins with its highest-relevance candidate and includes following candidates while the difference between the band leader's normalized relevance and their normalized relevance is at most `near_tie_threshold`. Candidates never move across bands.

Within each band, candidates are first partitioned by reliable hard-constraint violation count. Lower-violation partitions are selected before higher-violation partitions. MMR operates only within one such partition at a time.

### Constraint-aware metadata similarity

Similarity is a configurable weighted sum of Jaccard similarities over product metadata. With the V1 defaults:

```text
similarity(a, b) =
    0.40 * title_jaccard
  + 0.30 * category_jaccard
  + 0.20 * feature_jaccard
  + 0.10 * store_jaccard
```

Before similarity is calculated, tokens belonging to authoritative hard-constraint values are removed from both products' field representations. No other query tokens are removed. This prevents fixed requirements from masquerading as undesirable redundancy while retaining meaningful variation from soft and non-fixed terms.

Empty-versus-empty field sets have Jaccard similarity `0.0`. Configured similarity weights are normalized by their positive sum, allowing a field such as store to be disabled with weight `0.0`. If every weight is non-positive, total product similarity is `0.0`.

### Greedy MMR selection

For each candidate under consideration:

```text
max_similarity = max(similarity(candidate, selected_item) for selected_item in Selected)
mmr_utility = 0.90 * normalized_relevance - 0.10 * max_similarity
```

`Selected` is defined exactly as:

1. the protected prefix,
2. products selected from all earlier bands, and
3. products already selected from the current band.

The candidate with greatest MMR utility is selected next. Ties retain base order and then use `parent_asin` for determinism.

### Top-10 entry guard

A product whose base rank is numerically greater than `top10_boundary` may enter the final top 10 only when all three conditions hold against the base-top-10 product it would displace:

1. their normalized relevance difference is no greater than `near_tie_threshold`,
2. the promoted product has no additional hard-constraint violations, and
3. its maximum similarity at selection is at least `top10_min_redundancy_gain` lower than the displaced product's corresponding similarity.

After greedy selection, boundary-crossing promotions that fail any condition are reverted while preserving the relative policy order of all unaffected candidates.

## Diagnostics

Because greedy MMR produces a selection sequence rather than a globally comparable score, the reranker does not invent a new universal final score. Each `RankedCandidate.policy_adjustments` mapping contains numeric diagnostics:

- `max_similarity_when_selected`
- `redundancy_penalty_when_selected`
- `mmr_selection_utility`
- `selected_at_step`
- `hard_constraint_violations`
- `policy_band_index`
- `policy_band_size`
- `policy_band_count`
- `policy_swap_count`

For relevance-only candidates, selection diagnostics are neutral and `selected_at_step` follows base order. Pool-level diagnostics such as total band and swap counts are repeated on each result because the existing shared result shape has no separate list-diagnostics object.

## Error Handling and Determinism

- Invalid policy modes fall back to `uncertain`.
- Negative counts and thresholds are clamped to zero for use.
- Non-finite policy weights behave as zero.
- Missing or malformed product metadata produces empty token sets rather than an exception.
- The input candidates and product metadata are never mutated.
- Every policy tie has an explicit base-rank and `parent_asin` fallback.
- The reranker always returns the complete candidate pool with continuous one-based final ranks.

## Testing Strategy

Tests in `tests/test_reranker.py` will cover:

- buying and uncertain relevance preservation;
- rejection of a runtime `boundary` special case;
- protected-prefix stability;
- no movement across relevance bands;
- diversity promotion within a near-tied browsing band;
- protected and earlier selections contributing to redundancy;
- constraint-aware similarity removing only authoritative fixed values;
- hard-constraint guards preventing diversity from promoting a worse violation count;
- no hard guard arising from the temporary message parser;
- Top-10 entry guard acceptance and rejection paths;
- deterministic ties, complete-pool output, non-mutation, and policy diagnostics;
- configuration changes affecting each heuristic;
- preservation of existing budget and pointwise scorer tests.

After focused unit tests pass, run the full test suite and local evaluator. Acceptance criteria are:

- buying scenario metrics do not regress;
- browsing HR@10 does not regress, browsing MRR should improve where possible, and helpful promotions are at least as frequent as harmful promotions;
- overall recommended technical score does not regress;
- conclusions are based on aggregate scenario results, not one or two public examples.
